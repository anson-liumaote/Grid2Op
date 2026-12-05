"""Pick a small topology action set by coverage of danger states, instead of RL2Grid's global ranking.

RL2Grid's ranked list (66,978 actions) is 98% substation 16, so its top-N sets barely reach the
substations near the opponent's favourite lines. Here:

  collect  run the paper16 policy on training scenarios (the 50 evaluation scenarios of
           evaluate.py are excluded), and at every overloaded decision (max rho >= 1), plus a
           sample of the near-danger ones (0.95 <= max rho < 1), obs.simulate every candidate:
           all actions outside substation 16 plus RL2Grid's best sub-16 actions.
  select   greedy set cover on those results: repeatedly add the action that brings max rho
           under the target (1.0 for overloaded states, 0.95 for near-danger ones) in the most
           states not yet covered; once nothing covers anything new, add the action with the
           largest mean drop of max rho on the uncovered states. Index 0 is always do-nothing.

Examples:
    python select_actions.py collect --scenarios 120 --procs 3
    python select_actions.py select --sizes 50 100
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RANKED = os.path.join(ROOT, "data", "rl2grid_bus36-MO-v0_action_space_full.npy")
STATES = os.path.join(ROOT, "data", "select_actions_states.npz")
EVAL_SEED, EVAL_EPISODES = 12345, 50  # evaluate.py's scenario draw, excluded here


def candidate_pool(env, ranked, n_sub16):
    """Indices into the ranked list: every action not at substation 16, plus its top n_sub16."""
    sub_of = np.repeat(np.arange(env.n_sub), env.sub_info)
    sp = env.action_space
    subs = np.empty(len(ranked), int)
    for i in range(len(ranked)):
        a = sp.from_vect(np.asarray(ranked[i], dtype=np.float32))
        touched = np.flatnonzero(a.change_bus | (a.set_bus != 0))
        subs[i] = sub_of[touched[0]] if touched.size else -1
    sub16 = np.flatnonzero(subs == 16)[:n_sub16]
    others = np.flatnonzero((subs != 16) & (subs >= 0))
    return np.sort(np.concatenate([sub16, others])), subs


def _collect_worker(args):
    cids, cand, policy_ckpt, near_frac, seed = args
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, ROOT)
    from grid_env import GridEnv
    from model import ActorCritic, RunningObsNorm
    ck = torch.load(policy_ckpt, map_location="cpu")
    cfg = ck["args"]
    env = GridEnv(action_set=cfg["action_set"], rho_threshold=cfg["rho_threshold"],
                  heuristic=cfg["heuristic"], difficulty=cfg["difficulty"], reward=cfg["reward"],
                  obs=cfg["obs"], seed=seed)
    model = ActorCritic(ck["obs_dim"], ck["n_actions"], **ck["model_kwargs"])
    model.load_state_dict(ck["model"])
    model.eval()
    norm = RunningObsNorm.from_state(ck["obs_norm"])
    ranked = np.load(RANKED, mmap_mode="r")
    sp = env.env.action_space
    cand_acts = [sp.from_vect(np.asarray(ranked[i], dtype=np.float32)) for i in cand]
    policy_acts = [env.conv.from_gym(i) for i in range(env.n_actions)]
    rng = np.random.default_rng(seed)
    rows, meta = [], []
    for cid in cids:
        env.reset(chronic_id=int(cid), env_seed=seed + int(cid))
        o = env.obs
        while not env.done:
            rho = float(o.rho.max())
            if rho >= 1.0 or rng.random() < near_frac:
                sim = np.full(len(cand) + 1, np.inf, np.float32)
                for j, act in enumerate([env.do_nothing] + cand_acts):
                    so, _, sd, si = o.simulate(act)
                    if not (sd or si.get("is_illegal") or si.get("exception")):
                        sim[j] = so.rho.max()
                rows.append(sim)
                meta.append((int(cid), env.ep_steps, rho))
            with torch.no_grad():
                a = model.act(torch.as_tensor(norm(env.featurize(o), update=False))[None],
                              deterministic=True)[0].item()
            env.ep_decisions += 1
            o, _, d = env._sim_step(policy_acts[a])
            if not d:
                o, _, d = env._play_heuristic(o)
            env.done = d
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
    ranked = np.load(RANKED, mmap_mode="r")
    cand, subs = candidate_pool(env.env, ranked, a.sub16)
    print(f"{len(cand)} candidates ({np.sum(subs[cand] == 16)} at substation 16), "
          f"{len(ids)} training scenarios, {a.procs} processes", flush=True)
    t = time.time()
    jobs = [(ids[i::a.procs], cand, a.policy, a.near_frac, a.seed) for i in range(a.procs)]
    with Pool(a.procs) as p:
        out = p.map(_collect_worker, jobs)
    rows = [r for o in out for r in o[0]]
    meta = [m for o in out for m in o[1]]
    np.savez_compressed(a.out, sim=np.array(rows, np.float32), meta=np.array(meta, np.float64),
                        cand=cand, cand_subs=subs[cand], scenarios=ids)
    print(f"{len(rows)} states in {(time.time() - t) / 60:.0f} min -> {a.out}")


def select(a):
    D = np.load(a.states)
    sim, rho_now, cand, cand_subs = D["sim"], D["meta"][:, 2], D["cand"], D["cand_subs"]
    noop, sim = sim[:, 0], sim[:, 1:]
    target = np.where(rho_now >= 1.0, 1.0, 0.95)[:, None]
    covers = sim < target
    # drop of max rho vs do-nothing; a diverging/illegal outcome counts as no gain
    base = np.where(np.isfinite(noop), noop, 2.5)[:, None]
    gain = np.clip(base - np.where(np.isfinite(sim), sim, base + 1), 0, None)
    order, covered = [], np.zeros(len(sim), bool)
    for _ in range(max(a.sizes) - 1):
        new = (covers & ~covered[:, None]).sum(0)
        new[order] = -1
        if new.max() > 0:
            j = int(new.argmax())
        else:
            g = gain[~covered].mean(0) if (~covered).any() else gain.mean(0)
            g[order] = -1
            j = int(g.argmax())
        order.append(j)
        covered |= covers[:, j]
    over = rho_now >= 1.0
    ranked = np.load(a.ranked, mmap_mode="r")
    for k in a.sizes:
        pick = order[:k - 1]
        cov = covers[:, pick].any(1)
        vecs = np.concatenate([np.zeros((1, ranked.shape[1]), np.uint8),
                               np.asarray(ranked[cand[pick]]).astype(np.uint8)])
        path = os.path.join(ROOT, "data", f"custom_actions_k{k}.npz")
        np.savez(path, actions=vecs, ranked_index=np.concatenate([[-1], cand[pick]]),
                 subs=np.concatenate([[-1], cand_subs[pick]]))
        subs, cnt = np.unique(cand_subs[pick], return_counts=True)
        print(f"K={k}: covers {cov[over].mean():.0%} of {over.sum()} overloaded and "
              f"{cov[~over].mean():.0%} of {(~over).sum()} near-danger training states -> {path}")
        print("   actions per substation:", dict(zip(subs.tolist(), cnt.tolist())))
    # reference: RL2Grid's own top-50 (do-nothing + its first 49) on the same states
    top = np.flatnonzero(np.isin(cand, np.arange(1, 50)))
    print(f"RL2Grid top-50 on the same states: covers {covers[:, top].any(1)[over].mean():.0%} "
          f"overloaded, {covers[:, top].any(1)[~over].mean():.0%} near-danger "
          f"({len(top)} of its 49 are in the pool)")
    print(f"all {len(cand)} candidates: covers {covers.any(1)[over].mean():.0%} overloaded, "
          f"{covers.any(1)[~over].mean():.0%} near-danger")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--scenarios", type=int, default=120)
    c.add_argument("--procs", type=int, default=3)
    c.add_argument("--sub16", type=int, default=200, help="RL2Grid's best sub-16 actions to keep")
    c.add_argument("--near-frac", type=float, default=0.25,
                   help="share of near-danger decisions (max rho < 1) also simulated")
    c.add_argument("--policy", default=os.path.join(ROOT, "runs", "ppo36_paper16", "ckpt.pt"))
    c.add_argument("--seed", type=int, default=2026)
    c.add_argument("--out", default=STATES)
    s = sub.add_parser("select")
    s.add_argument("--states", default=STATES)
    s.add_argument("--ranked", default=RANKED)
    s.add_argument("--sizes", type=int, nargs="+", default=[50, 100])
    a = p.parse_args()
    collect(a) if a.cmd == "collect" else select(a)


if __name__ == "__main__":
    main()
