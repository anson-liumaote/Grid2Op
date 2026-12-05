"""Brute-force "Teacher" over all of RL2Grid's 66,978 topology actions, with N-1 states.

Following the Teacher of Binbinchen (L2RPN NeurIPS 2020, 2nd) and the N-1 Teacher of Lehna et
al. 2023, but scored for our opponent:

  collect  play the K100 PPO policy on training scenarios (evaluate.py's 50 evaluation
           scenarios excluded) and, with grid2op's Simulator (pure power flow at the current
           time step, no legality or cooldown checks), evaluate every candidate action in
             - corrective items: decisions where max rho >= 1 (the policy's own danger states)
             - N-1 items: every --n1-every steps of safe operation, each of the opponent's 10
               lines disconnected in turn, then the candidate applied (the attack the opponent
               could make next)
           An outcome that diverges, or reconnects a line that was out (an attacked line is
           locked by its cooldown), counts as inf.
  report   per item: max rho with do-nothing, with the best of all candidates, with the best
           action of a given set (default data/custom_actions_k100.npz)

Example:
    python teacher_actions.py collect --scenarios 14 --procs 14 --n1-every 1500 --corr-max 2
    python teacher_actions.py report data/teacher_test.npz
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RANKED = os.path.join(ROOT, "data", "rl2grid_bus36-MO-v0_action_space_full.npy")
POLICY = os.path.join(ROOT, "runs", "ppo36_k100", "ckpt.pt")
EVAL_SEED, EVAL_EPISODES = 12345, 50  # evaluate.py's scenario draw, excluded here
KIND_CORR, KIND_N1 = 0, 1


def score(base, base_status, acts):
    """Max rho after each action applied to the Simulator `base` (inf if invalid)."""
    out = np.full(len(acts), np.inf, np.float32)
    for j, a in enumerate(acts):
        s = base.predict(a, do_copy=True)
        if s.converged:
            o = s.current_obs
            if not np.any(o.line_status & ~base_status):
                out[j] = o.rho.max()
    return out


def _worker(args):
    cids, cand_idx, a = args
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, ROOT)
    from grid_env import GridEnv
    from model import ActorCritic, RunningObsNorm
    ck = torch.load(a.policy, map_location="cpu", weights_only=False)
    cfg = ck["args"]
    env = GridEnv(action_set=cfg["action_set"], rho_threshold=cfg["rho_threshold"],
                  heuristic=cfg["heuristic"], reward=cfg["reward"], obs=cfg["obs"],
                  action_file=cfg["action_file"], seed=a.seed)
    model = ActorCritic(ck["obs_dim"], ck["n_actions"], **ck["model_kwargs"])
    model.load_state_dict(ck["model"])
    model.eval()
    norm = RunningObsNorm.from_state(ck["obs_norm"])
    sp = env.env.action_space
    ranked = np.load(RANKED, mmap_mode="r")
    acts = [sp.from_vect(np.asarray(ranked[i], np.float32)) for i in cand_idx]
    policy_acts = [env.conv.from_gym(i) for i in range(env.n_actions)]
    names = list(env.env.name_line)
    lines = [names.index(n) for n in env.env._kwargs_opponent["lines_attacked"]]
    discs = {l: sp({"set_line_status": [(l, -1)]}) for l in lines}
    rows, meta = [], []

    def add_corrective(o, cid):
        sim = o.get_simulator()
        rows.append(score(sim, o.line_status.copy(), acts))
        meta.append((cid, env.ep_steps, KIND_CORR, -1, float(o.rho.max())))

    def add_n1(o, cid):
        sim = o.get_simulator()
        for l in lines:
            if not o.line_status[l]:
                continue
            base = sim.predict(discs[l], do_copy=True)
            if not base.converged:
                continue
            rows.append(score(base, base.current_obs.line_status.copy(), acts))
            meta.append((cid, env.ep_steps, KIND_N1, l, float(base.current_obs.rho.max())))

    for cid in cids:
        cid = int(cid)
        # our own loop instead of env.reset/step, so that safe steps can be sampled too
        env.env.seed(a.seed + cid)
        env.env.set_id(cid)
        o = env.env.reset()
        env.ep_steps, done, n_corr, next_n1 = 0, False, 0, a.n1_every // 2
        while not done:
            if env._safe(o):
                if env.ep_steps >= next_n1 and o.line_status[lines].all():
                    add_n1(o, cid)
                    next_n1 = env.ep_steps + a.n1_every
                act = env._rl2grid_plan(o)[0]
            else:
                if o.rho.max() >= 1.0 and n_corr < a.corr_max:
                    add_corrective(o, cid)
                    n_corr += 1
                with torch.no_grad():
                    i = model.act(torch.as_tensor(norm(env.featurize(o), update=False))[None],
                                  deterministic=True)[0].item()
                act = policy_acts[i]
            o, _, done, _ = env.env.step(act)
            env.ep_steps += 1
        print(f"  scenario {cid}: {env.ep_steps} steps, items so far {len(rows)}", flush=True)
    return rows, meta


def collect(a):
    from multiprocessing import Pool
    sys.path.insert(0, ROOT)
    from grid_env import GridEnv
    env = GridEnv(action_set="rl2grid", obs="rl2grid", heuristic="rl2grid", reward="rl2grid")
    n = env.n_chronics
    eval_ids = set(np.random.default_rng(EVAL_SEED).choice(n, EVAL_EPISODES, replace=False).tolist())
    train_ids = np.array([c for c in range(n) if c not in eval_ids])
    ids = np.random.default_rng(a.seed).choice(train_ids, a.scenarios, replace=False)
    cand = (np.arange(len(np.load(RANKED, mmap_mode="r"))) if a.candidates is None
            else np.load(a.candidates)["index"])
    print(f"{len(cand)} candidates, {len(ids)} training scenarios, {a.procs} processes",
          flush=True)
    t = time.time()
    with Pool(a.procs) as p:
        out = p.map(_worker, [(ids[i::a.procs], cand, a) for i in range(a.procs)])
    rows = np.array([r for o in out for r in o[0]], np.float16)
    meta = np.array([m for o in out for m in o[1]], np.float64)
    np.savez_compressed(a.out, sim=rows, meta=meta, cand=cand, scenarios=ids)
    kinds = meta[:, 2] if len(meta) else np.array([])
    print(f"{len(rows)} items ({np.sum(kinds == KIND_CORR):.0f} corrective, "
          f"{np.sum(kinds == KIND_N1):.0f} N-1) in {(time.time() - t) / 60:.1f} min -> {a.out}")


def report(a):
    D = np.load(a.states)
    sim, meta, cand = D["sim"].astype(np.float32), D["meta"], D["cand"]
    ref = np.load(a.ref)["ranked_index"]
    ref_cols = np.flatnonzero(np.isin(cand, ref[ref >= 0]))
    noop, kind = meta[:, 4], meta[:, 2]
    best_all = sim.min(1)
    best_ref = sim[:, ref_cols].min(1) if len(ref_cols) else np.full(len(sim), np.inf)
    print(f"{len(sim)} items, {len(cand)} candidates; reference set {a.ref}: "
          f"{len(ref_cols)} of its actions among the candidates")
    for k, name in ((KIND_CORR, "corrective"), (KIND_N1, "N-1")):
        m = kind == k
        if not m.any():
            continue
        print(f"{name:>10}: {m.sum()} items, do-nothing max rho >= 1 in {np.mean(noop[m] >= 1):.0%}; "
              f"fixable (< 1) by all candidates {np.mean(best_all[m] < 1):.0%}, by reference set "
              f"{np.mean(best_ref[m] < 1):.0%}; median best rho all {np.median(best_all[m]):.2f} "
              f"vs reference {np.median(best_ref[m]):.2f}")
    print(f"invalid/diverged outcomes: {np.mean(~np.isfinite(sim)):.0%}")
    # which actions are the best ones (Teacher frequency count)
    hit = np.isfinite(best_all) & (best_all < 1)
    winners, counts = np.unique(cand[sim[hit].argmin(1)], return_counts=True)
    top = np.argsort(counts)[::-1][:10]
    print("most frequent best actions (ranked index: count):",
          ", ".join(f"{winners[i]}: {counts[i]}" for i in top))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--scenarios", type=int, default=14)
    c.add_argument("--procs", type=int, default=14)
    c.add_argument("--n1-every", type=int, default=1500,
                   help="simulator steps of safe operation between N-1 samples")
    c.add_argument("--corr-max", type=int, default=2,
                   help="corrective items per scenario (first decisions with max rho >= 1)")
    c.add_argument("--candidates", default=None,
                   help=".npz with an 'index' array into RL2Grid's list (default: all 66,978)")
    c.add_argument("--policy", default=POLICY)
    c.add_argument("--seed", type=int, default=2027)
    c.add_argument("--out", default=os.path.join(ROOT, "data", "teacher_test.npz"))
    r = sub.add_parser("report")
    r.add_argument("states")
    r.add_argument("--ref", default=os.path.join(ROOT, "data", "custom_actions_k100.npz"))
    a = p.parse_args()
    collect(a) if a.cmd == "collect" else report(a)


if __name__ == "__main__":
    main()
