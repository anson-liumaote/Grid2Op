"""Evaluate a PPO checkpoint against the do-nothing baseline on fixed scenarios.

Example:
    python evaluate.py runs/ppo36/ckpt.pt --episodes 20
"""
import argparse

import numpy as np
import torch

from grid_env import GridEnv
from model import ActorCritic


def run(env, chronic_ids, policy):
    steps = []
    for cid in chronic_ids:
        obs, done = env.reset(chronic_id=int(cid)), False
        while not done:
            obs, _, done, info = env.step(policy(obs))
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
                  reward=cfg.get("reward", "l2rpn"), seed=a.seed)
    model = ActorCritic(ck["obs_dim"], ck["n_actions"], cfg["hidden"])
    model.load_state_dict(ck["model"])
    model.eval()

    def ppo_policy(obs):
        with torch.no_grad():
            return model.act(torch.as_tensor(obs)[None], deterministic=True)[0].item()

    ids = np.random.default_rng(a.seed).choice(env.n_chronics, a.episodes, replace=False)
    # action 0 is do-nothing in every action set; below the threshold the heuristic still runs
    baseline = "do-nothing" if heuristic == "idle" else f"{heuristic}-only"
    for name, pol in ((baseline, lambda o: 0), ("ppo", ppo_policy)):
        steps, max_steps = run(env, ids, pol)
        print(f"{name:>10}: mean survived {steps.mean():.0f}/{max_steps} steps, "
              f"median {np.median(steps):.0f}, full survival {np.mean(steps >= max_steps):.0%}")


if __name__ == "__main__":
    main()
