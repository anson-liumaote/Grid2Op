"""Check action sets on the 50 evaluation scenarios of evaluate.py (paired seeds), without training.

  events  replay the paper16 policy; at the first decision of each attack that leaves a line
          overloaded, does any action of the set bring max rho below 1 (one-step simulate)?
  greedy  one-step greedy agent: in danger, simulate every action of the set and play the one
          with the lowest max rho (the ceiling check used for RL2Grid's difficulty levels).

Each set is an .npz with an "actions" array of action vectors (index 0 = do-nothing).

Example:
    python validate_actions.py greedy data/custom_actions_k50.npz
    python validate_actions.py events data/rl2grid_bus36-MO-v0_actions.npz:50 data/custom_actions_k50.npz
"""
import sys
import warnings

import numpy as np
import torch

from grid_env import GridEnv
from model import ActorCritic, RunningObsNorm

SEED, EPISODES = 12345, 50
POLICY = "runs/ppo36_paper16/ckpt.pt"


def load_set(env, spec):
    path, _, n = spec.partition(":")
    vecs = np.load(path)["actions"]
    vecs = vecs[:int(n)] if n else vecs
    return [env.env.action_space.from_vect(v.astype(np.float32)) for v in vecs]


def best_rho(obs, acts):
    best, arg = np.inf, 0
    for i, act in enumerate(acts):
        so, _, sd, si = obs.simulate(act)
        if not (sd or si.get("is_illegal") or si.get("exception")) and so.rho.max() < best - 1e-6:
            best, arg = float(so.rho.max()), i
    return best, arg


def greedy(env, ids, acts):
    steps = []
    for cid in ids:
        env.reset(chronic_id=int(cid), env_seed=SEED + int(cid))
        o = env.obs
        while not env.done:
            act = acts[best_rho(o, acts)[1]]
            env.ep_decisions += 1
            o, _, d = env._sim_step(act)
            if not d:
                o, _, d = env._play_heuristic(o)
            env.done = d
        steps.append(env.ep_steps)
    return np.array(steps)


def events(env, ids, sets):
    ck = torch.load(POLICY, map_location="cpu")
    model = ActorCritic(ck["obs_dim"], ck["n_actions"], **ck["model_kwargs"])
    model.load_state_dict(ck["model"])
    model.eval()
    norm = RunningObsNorm.from_state(ck["obs_norm"])
    policy_acts = [env.conv.from_gym(i) for i in range(env.n_actions)]
    hits = np.zeros(len(sets), int)
    n = 0
    for cid in ids:
        env.reset(chronic_id=int(cid), env_seed=SEED + int(cid))
        o, seen = env.obs, set()
        while not env.done:
            att = frozenset(np.flatnonzero(~o.line_status & (o.time_before_cooldown_line > 12)).tolist())
            if att and o.rho.max() > 1.0 and att not in seen:
                seen.add(att)
                n += 1
                hits += [best_rho(o, acts)[0] < 1.0 for acts in sets]
            with torch.no_grad():
                a = model.act(torch.as_tensor(norm(env.featurize(o), update=False))[None],
                              deterministic=True)[0].item()
            env.ep_decisions += 1
            o, _, d = env._sim_step(policy_acts[a])
            if not d:
                o, _, d = env._play_heuristic(o)
            env.done = d
    return hits, n


def main():
    warnings.filterwarnings("ignore")
    mode, specs = sys.argv[1], sys.argv[2:]
    env = GridEnv(action_set="rl2grid", obs="rl2grid", heuristic="rl2grid", reward="rl2grid",
                  seed=SEED)
    ids = np.random.default_rng(SEED).choice(env.n_chronics, EPISODES, replace=False)
    sets = [load_set(env, s) for s in specs]
    if mode == "events":
        hits, n = events(env, ids, sets)
        for s, h in zip(specs, hits):
            print(f"{s}: {h}/{n} = {h / n:.0%} of attack-overload events fixable")
    else:
        for s, acts in zip(specs, sets):
            steps = greedy(env, ids, acts)
            print(f"greedy {s} ({len(acts)} actions): mean {steps.mean():.0f}, median "
                  f"{np.median(steps):.0f}, capped at 2006 {np.minimum(steps, 2006).mean():.0f}")
            print("steps", steps.tolist(), flush=True)


if __name__ == "__main__":
    main()
