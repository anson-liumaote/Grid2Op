"""PPO (clip) for the Grid2Op 36-substation grid.

Example:
    python ppo.py --num-envs 12 --total-steps 2000000 --run-name ppo36
"""
import argparse
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from model import ActorCritic
from rollout import AsyncRollouts


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default=time.strftime("ppo36_%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # environment
    p.add_argument("--num-envs", type=int, default=12)
    p.add_argument("--action-set", choices=["line", "full", "rl2grid"], default="line")
    p.add_argument("--difficulty", type=int, choices=[0, 1, 2], default=0,
                   help="rl2grid action set size: 0 = 50, 1 = 302, 2 = 1829 actions")
    p.add_argument("--rho-threshold", type=float, default=0.95,
                   help="agent acts only when max line loading >= this; 0 = act every step")
    p.add_argument("--heuristic", choices=["idle", "recovery"], default="idle",
                   help="what to play below --rho-threshold: do nothing, or reconnect lines "
                        "and restore the original topology (RL2Grid 'R')")
    p.add_argument("--reward", choices=["l2rpn", "rl2grid"], default="l2rpn",
                   help="l2rpn: line margins, summed over the heuristic's steps; rl2grid: "
                        "RL2Grid's survival + overload reward, agent's own step only")
    # PPO
    p.add_argument("--total-steps", type=int, default=2_000_000, help="total agent decisions")
    p.add_argument("--rollout-len", type=int, default=256, help="decisions per env per update")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--save-every", type=int, default=20, help="updates between checkpoints")
    return p.parse_args()


class ReturnNormalizer:
    """Scales rewards by the running std of the discounted return (as in VecNormalize)."""

    def __init__(self, num_envs, gamma):
        self.ret = np.zeros(num_envs)
        self.gamma = gamma
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def __call__(self, rew, done):
        self.ret = self.ret * self.gamma + rew
        b_mean, b_var, b_n = self.ret.mean(), self.ret.var(), len(self.ret)
        delta, tot = b_mean - self.mean, self.count + b_n
        self.var = (self.var * self.count + b_var * b_n + delta**2 * self.count * b_n / tot) / tot
        self.mean, self.count = self.mean + delta * b_n / tot, tot
        self.ret[done] = 0.0
        return np.clip(rew / np.sqrt(self.var + 1e-8), -10.0, 10.0)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    run_dir = os.path.join("runs", args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    writer = SummaryWriter(run_dir)

    envs = AsyncRollouts(args.num_envs, seed=args.seed, hidden=args.hidden,
                         action_set=args.action_set, rho_threshold=args.rho_threshold,
                         heuristic=args.heuristic, difficulty=args.difficulty,
                         reward=args.reward)
    N, T = args.num_envs, args.rollout_len
    model = ActorCritic(envs.obs_dim, envs.n_actions, args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    print(f"device={device} obs_dim={envs.obs_dim} n_actions={envs.n_actions} "
          f"params={sum(p.numel() for p in model.parameters()):,}")

    rew_norm = ReturnNormalizer(N, args.gamma)
    ep_steps, ep_rets, ep_survived = deque(maxlen=100), deque(maxlen=100), deque(maxlen=100)
    num_updates = max(1, args.total_steps // (N * T))
    global_step, sim_steps, t0 = 0, 0, time.time()

    def save():
        torch.save({"model": model.state_dict(), "args": vars(args), "obs_dim": envs.obs_dim,
                    "n_actions": envs.n_actions, "global_step": global_step},
                   os.path.join(run_dir, "ckpt.pt"))

    try:
        for update in range(1, num_updates + 1):
            lr = args.lr * (1.0 - (update - 1) / num_updates)
            opt.param_groups[0]["lr"] = lr

            # ---- collect rollout (workers run independently, see rollout.py) ----
            data, last_val, episodes = envs.collect(model, T)
            rew = np.stack([rew_norm(data["rew"][t], data["done"][t]) for t in range(T)])
            obs_buf = torch.as_tensor(data["obs"], device=device)
            act_buf = torch.as_tensor(data["act"], device=device)
            logp_buf = torch.as_tensor(data["logp"], device=device)
            val_buf = torch.as_tensor(data["val"], device=device)
            rew_buf = torch.as_tensor(rew, dtype=torch.float32, device=device)
            done_buf = torch.as_tensor(data["done"], dtype=torch.float32, device=device)
            last_val = torch.as_tensor(last_val, device=device)
            global_step += N * T
            for e in episodes:
                sim_steps += e["steps"]
                ep_steps.append(e["steps"])
                ep_rets.append(e["return"])
                ep_survived.append(e["steps"] >= e["max_steps"])

            # ---- GAE ----
            with torch.no_grad():
                adv = torch.zeros_like(rew_buf)
                gae = torch.zeros(N, device=device)
                for t in reversed(range(T)):
                    next_val = last_val if t == T - 1 else val_buf[t + 1]
                    nonterminal = 1.0 - done_buf[t]
                    delta = rew_buf[t] + args.gamma * next_val * nonterminal - val_buf[t]
                    gae = delta + args.gamma * args.gae_lambda * nonterminal * gae
                    adv[t] = gae
                ret = adv + val_buf

            # ---- PPO update ----
            b_obs, b_act = obs_buf.reshape(T * N, -1), act_buf.reshape(-1)
            b_logp, b_adv, b_ret = logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1)
            batch = T * N
            mb_size = batch // args.minibatches
            clipfracs = []
            for _ in range(args.epochs):
                perm = torch.randperm(batch, device=device)
                for s in range(0, batch, mb_size):
                    idx = perm[s:s + mb_size]
                    _, new_logp, entropy, new_val = model.act(b_obs[idx], b_act[idx])
                    ratio = (new_logp - b_logp[idx]).exp()
                    mb_adv = b_adv[idx]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(-mb_adv * ratio,
                                        -mb_adv * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                    v_loss = 0.5 * (new_val - b_ret[idx]).pow(2).mean()
                    ent = entropy.mean()
                    loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    opt.step()
                    clipfracs.append(((ratio - 1).abs() > args.clip).float().mean().item())

            # ---- logging ----
            elapsed = time.time() - t0
            stats = {
                "charts/ep_survived_steps": np.mean(ep_steps) if ep_steps else float("nan"),
                "charts/ep_return": np.mean(ep_rets) if ep_rets else float("nan"),
                "charts/ep_full_survival_rate": np.mean(ep_survived) if ep_survived else float("nan"),
                "charts/decisions_per_sec": global_step / elapsed,
                "charts/lr": lr,
                "loss/policy": pg_loss.item(), "loss/value": v_loss.item(),
                "loss/entropy": ent.item(), "loss/clipfrac": float(np.mean(clipfracs)),
            }
            for k, v in stats.items():
                writer.add_scalar(k, v, global_step)
            print(f"upd {update}/{num_updates} step {global_step:,} | "
                  f"survived {stats['charts/ep_survived_steps']:.0f} "
                  f"ret {stats['charts/ep_return']:.1f} "
                  f"full {stats['charts/ep_full_survival_rate']:.2f} | "
                  f"pg {pg_loss.item():+.3f} v {v_loss.item():.3f} ent {ent.item():.3f} "
                  f"clip {stats['loss/clipfrac']:.2f} | {global_step / elapsed:.0f} dec/s "
                  f"({len(ep_steps)} eps)", flush=True)
            if update % args.save_every == 0:
                save()
    finally:
        save()
        envs.close()
        writer.close()
        print(f"saved {os.path.join(run_dir, 'ckpt.pt')}")


if __name__ == "__main__":
    main()
