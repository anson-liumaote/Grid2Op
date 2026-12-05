"""Asynchronous rollout collection.

Each worker process owns one GridEnv and a CPU copy of the policy and collects a whole
rollout on its own; workers only synchronise once per rollout, to receive new weights.

Why not a lock-step vector env: one agent decision takes anywhere from 0.3 ms to ~500 ms
(a long safe stretch played by the heuristic, or an episode reset), so stepping 15 envs in
lock-step waits for the slowest one at every decision. Measured on this machine: 1 env alone
runs ~52 decisions/s, but 15 lock-stepped envs together only ~100 decisions/s.
"""
import multiprocessing as mp

import numpy as np
import torch

from grid_env import GridEnv
from model import ActorCritic, RunningObsNorm


def _worker(conn, env_kwargs, model_kwargs, norm_obs, seed, norm_state=None):
    torch.set_num_threads(1)  # 15 workers share 16 cores
    torch.manual_seed(seed)
    env = GridEnv(seed=seed, **env_kwargs)
    model = ActorCritic(env.obs_dim, env.n_actions, **model_kwargs).eval()
    # per-env running normalization, as RL2Grid's NormalizeObservation inside each vector env;
    # the buffer stores the normalized observations the policy actually saw
    norm = RunningObsNorm(env.obs_dim) if norm_obs else (lambda x: x)
    if norm_obs and norm_state is not None:  # resumed run: continue from saved statistics
        norm = RunningObsNorm.from_state(norm_state)
    conn.send((env.obs_dim, env.n_actions))
    obs = norm(env.reset())
    pending = list(env.finished_in_reset)  # episodes that ended inside reset()
    try:
        while True:
            cmd, data = conn.recv()
            if cmd != "rollout":
                break
            weights, T = data
            model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
            buf = {
                "obs": np.zeros((T, env.obs_dim), np.float32),
                "act": np.zeros(T, np.int64),
                "logp": np.zeros(T, np.float32),
                "val": np.zeros(T, np.float32),
                "rew": np.zeros(T, np.float32),
                "done": np.zeros(T, bool),
            }
            episodes, pending = pending, []
            with torch.no_grad():
                for t in range(T):
                    action, logp, _, value = model.act(torch.as_tensor(obs)[None])
                    a = int(action)
                    buf["obs"][t], buf["act"][t] = obs, a
                    buf["logp"][t], buf["val"][t] = logp.item(), value.item()
                    obs, r, done, info = env.step(a)
                    buf["rew"][t], buf["done"][t] = r, done
                    if done:  # auto-reset: obs now starts the next episode
                        episodes.append(info["episode"])
                        obs = env.reset()
                        episodes += env.finished_in_reset
                    obs = norm(obs)
                last_val = model.value(torch.as_tensor(obs)[None]).item()
            conn.send((buf, last_val, episodes, norm.state() if norm_obs else None))
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        conn.close()


class AsyncRollouts:
    """N GridEnv workers; collect(model, T) returns arrays shaped [T, N, ...]."""

    def __init__(self, num_envs, seed=0, model_kwargs=None, norm_obs=False, norm_state=None,
                 **env_kwargs):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, daemon=True,
                            args=(child, env_kwargs, model_kwargs or {}, norm_obs, seed + i,
                                  norm_state))
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        self.obs_dim, self.n_actions = [c.recv() for c in self.conns][0]
        self.num_envs = num_envs

    def collect(self, model, T):
        """Run T decisions in every env with the current weights of `model`.

        Returns (data, last_val, episodes, obs_norms): data[k] has shape [T, N, ...], last_val
        [N] is the value of each env's observation after the rollout (for bootstrapping),
        episodes lists the info["episode"] dicts of the episodes that ended during the rollout,
        and obs_norms the envs' observation statistics (None without --norm-obs).
        """
        weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        for c in self.conns:
            c.send(("rollout", (weights, T)))
        results = [c.recv() for c in self.conns]
        data = {k: np.stack([r[0][k] for r in results], axis=1) for k in results[0][0]}
        last_val = np.array([r[1] for r in results], np.float32)
        episodes = [e for r in results for e in r[2]]
        obs_norms = [r[3] for r in results]
        return data, last_val, episodes, None if obs_norms[0] is None else obs_norms

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
