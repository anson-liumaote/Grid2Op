"""Evaluate a PPO checkpoint against the do-nothing baseline on fixed scenarios.

Each scenario is run with the same grid2op seed for both policies (seed + scenario id), so
the opponent's random attacks are the same and the comparison is paired. Before 2026-11-30
the env was seeded once and the PPO episodes ran after the baseline's, i.e. with different
random attacks; numbers from before then are not comparable with these.

Example:
    python evaluate.py runs/ppo36/ckpt.pt --episodes 20
"""
import argparse

import numpy as np
import torch

from grid_env import GridEnv
from model import ActorCritic, RunningObsNorm


def run(env, chronic_ids, policy, seed):
    steps = []
    for cid in chronic_ids:
        obs = env.reset(chronic_id=int(cid), env_seed=seed + int(cid))
        # the episode can end inside reset(), while the heuristic is still in control
        info = {"episode": env.finished_in_reset[-1]} if env.done else {}
        while not env.done:
            obs, _, _, info = env.step(policy(obs))
        steps.append(info["episode"]["steps"])
    return np.array(steps), info["episode"]["max_steps"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=12345)
    a = p.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu")
    cfg = ck["args"]
    heuristic = cfg.get("heuristic", "idle")  # older checkpoints predate these options
    env = GridEnv(action_set=cfg["action_set"], rho_threshold=cfg["rho_threshold"],
                  heuristic=heuristic, difficulty=cfg.get("difficulty", 0),
                  reward=cfg.get("reward", "l2rpn"), obs=cfg.get("obs", "custom"), seed=a.seed,
                  action_file=cfg.get("action_file"))
    model = ActorCritic(ck["obs_dim"], ck["n_actions"],
                        **ck.get("model_kwargs", {"hidden": cfg["hidden"]}))
    model.load_state_dict(ck["model"])
    model.eval()
    # training statistics pooled over the envs, frozen here (RL2Grid's evaluation env instead
    # learns its own statistics online)
    norm = RunningObsNorm.from_state(ck["obs_norm"]) if ck.get("obs_norm") else None

    def ppo_policy(obs):
        if norm is not None:
            obs = norm(obs, update=False)
        with torch.no_grad():
            return model.act(torch.as_tensor(obs)[None], deterministic=True)[0].item()

    ids = np.random.default_rng(a.seed).choice(env.n_chronics, a.episodes, replace=False)
    # action 0 is do-nothing in every action set; below the threshold the heuristic still runs
    baseline = "do-nothing" if heuristic == "idle" else f"{heuristic}-only"
    results = {}
    for name, pol in ((baseline, lambda o: 0), ("ppo", ppo_policy)):
        steps, max_steps = run(env, ids, pol, a.seed)
        results[name] = steps
        print(f"{name:>10}: mean survived {steps.mean():.0f}/{max_steps} steps, "
              f"median {np.median(steps):.0f}, full survival {np.mean(steps >= max_steps):.0%}")
    diff = results["ppo"] - results[baseline]
    half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
    print(f"ppo - {baseline}: mean {diff.mean():+.0f} steps (95% CI {diff.mean() - half:+.0f} "
          f"to {diff.mean() + half:+.0f}); better {(diff > 0).sum()}, same {(diff == 0).sum()}, "
          f"worse {(diff < 0).sum()} of {len(diff)}")


if __name__ == "__main__":
    main()
