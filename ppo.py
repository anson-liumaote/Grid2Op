"""PPO (clip) for the Grid2Op 36-substation grid.

Examples:
    python ppo.py --num-envs 12 --total-steps 2000000 --run-name ppo36
    python ppo.py --preset rl2grid --run-name ppo36_paper   # RL2Grid's PPO setup, see PRESETS
"""
import argparse
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from model import INITS, ActorCritic, RunningObsNorm
from rollout import AsyncRollouts

# Named sets of defaults; flags given on the command line still override them.
PRESETS = {
    # RL2Grid's PPO for bus36-MO-v0 (github emarche/RL2Grid: alg/ppo/config.py, env/config.py,
    # env/utils.py, env/heuristic.py). Not reproduced: its periodic deterministic evaluation
    # during training, and its observation statistics are per env and never pooled.
    "rl2grid": dict(
        num_envs=50, action_set="rl2grid", difficulty=0, rho_threshold=0.95,
        heuristic="rl2grid", scenarios="rl2grid", reward="rl2grid", obs="rl2grid",
        norm_obs=True, norm_reward=False,
        total_steps=80_000_000, time_limit=2790, rollout_len=400, epochs=40, minibatches=4,
        gamma=0.9, gae_lambda=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=10.0,
        actor_layers=[256, 128, 64], critic_layers=[512, 256, 128], init="xavier",
        actor_lr=3e-5, critic_lr=3e-4, split_update=True, clip_vloss=True,
    ),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["none", *PRESETS], default="none")
    p.add_argument("--run-name", default=time.strftime("ppo36_%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # environment
    p.add_argument("--num-envs", type=int, default=12)
    p.add_argument("--action-set", choices=["line", "full", "rl2grid"], default="line")
    p.add_argument("--difficulty", type=int, choices=[0, 1, 2], default=0,
                   help="rl2grid action set size: 0 = 50, 1 = 302, 2 = 1829 actions")
    p.add_argument("--action-file", default=None,
                   help="with --action-set rl2grid: load this .npz of action vectors instead "
                        "of RL2Grid's list (e.g. data/custom_actions_k100.npz); --difficulty "
                        "is then ignored")
    p.add_argument("--rho-threshold", type=float, default=0.95,
                   help="agent acts only when max line loading >= this; 0 = act every step")
    p.add_argument("--heuristic", choices=["idle", "recovery", "rl2grid"], default="idle",
                   help="what to play below --rho-threshold: do nothing, reconnect lines and "
                        "restore the original topology (our version of RL2Grid 'R'), or "
                        "RL2Grid's own 'R' (see grid_env.py)")
    p.add_argument("--scenarios", choices=["random", "rl2grid"], default="random",
                   help="training scenario order: uniform random, or RL2Grid's (shuffled "
                        "cycle, episodes starting in danger skipped)")
    p.add_argument("--reward", choices=["l2rpn", "rl2grid"], default="l2rpn",
                   help="l2rpn: line margins, summed over the heuristic's steps; rl2grid: "
                        "RL2Grid's survival + overload reward, agent's own step only")
    p.add_argument("--obs", choices=["custom", "rl2grid"], default="custom",
                   help="custom: hand-scaled features; rl2grid: RL2Grid's raw attributes")
    p.add_argument("--norm-obs", action=argparse.BooleanOptionalAction, default=False,
                   help="running mean/std observation normalization per env (RL2Grid)")
    p.add_argument("--norm-reward", action=argparse.BooleanOptionalAction, default=True,
                   help="scale rewards by the running std of the discounted return")
    # PPO
    p.add_argument("--total-steps", type=int, default=2_000_000, help="total agent decisions")
    p.add_argument("--time-limit", type=float, default=0,
                   help="stop after this many minutes (0 = no limit); the learning rate is "
                        "still annealed over --total-steps, as in RL2Grid")
    p.add_argument("--rollout-len", type=int, default=256, help="decisions per env per update")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4,
                   help="learning rate (one optimizer), or the default of the two below")
    p.add_argument("--actor-lr", type=float, default=None)
    p.add_argument("--critic-lr", type=float, default=None)
    p.add_argument("--split-update", action=argparse.BooleanOptionalAction, default=False,
                   help="separate optimizers, losses and gradient clipping for actor and "
                        "critic (RL2Grid) instead of one combined loss")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--clip-vloss", action=argparse.BooleanOptionalAction, default=False,
                   help="clip the value update to +-clip around the rollout's values")
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    # network
    p.add_argument("--hidden", type=int, default=512,
                   help="width of both 2-layer MLPs unless --actor/--critic-layers are given")
    p.add_argument("--actor-layers", type=int, nargs="+", default=None)
    p.add_argument("--critic-layers", type=int, nargs="+", default=None)
    p.add_argument("--init", choices=INITS, default="orthogonal")
    p.add_argument("--save-every", type=int, default=20, help="updates between checkpoints")
    p.add_argument("--lr-schedule-start", type=int, default=0,
                   help="decision count where the linear learning-rate decay starts (from the "
                        "full rate down to 0 at --total-steps); to train a finished run "
                        "longer, --resume it with a larger --total-steps and this set to the "
                        "checkpoint's decision count")
    p.add_argument("--resume", default=None,
                   help="continue from this ckpt.pt: weights, decision count (so the learning "
                        "rate schedule picks up where it stopped), observation statistics and, "
                        "if saved, optimizer state; pass the same training options as before "
                        "(a different --seed avoids replaying the same scenario order)")

    preset = p.parse_known_args()[0].preset
    if preset != "none":
        p.set_defaults(**PRESETS[preset])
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

    model_kwargs = dict(hidden=args.hidden, actor_layers=args.actor_layers,
                        critic_layers=args.critic_layers, init=args.init)
    ck, norm_state = None, None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        keep = ("seed", "run_name", "time_limit", "resume", "save_every", "device",
                # extending a run: a new learning-rate schedule over more decisions
                "total_steps", "lr", "actor_lr", "critic_lr", "lr_schedule_start")
        diff = {k: (v, args_v) for k, v in ck["args"].items()
                if k not in keep and (args_v := vars(args).get(k)) != v}
        if diff:
            raise SystemExit(f"--resume: options differ from the checkpoint's (saved, given): {diff}")
        if ck.get("obs_norm"):  # pooled over the envs: give each env its share of the count
            s = ck["obs_norm"]
            norm_state = {"mean": np.asarray(s["mean"], np.float64),
                          "var": np.asarray(s["var"], np.float64),
                          "count": float(s["count"]) / args.num_envs}
    envs = AsyncRollouts(args.num_envs, seed=args.seed, model_kwargs=model_kwargs,
                         norm_obs=args.norm_obs, norm_state=norm_state, action_set=args.action_set,
                         rho_threshold=args.rho_threshold, heuristic=args.heuristic,
                         difficulty=args.difficulty, reward=args.reward, obs=args.obs,
                         scenarios=args.scenarios, action_file=args.action_file)
    N, T = args.num_envs, args.rollout_len
    model = ActorCritic(envs.obs_dim, envs.n_actions, **model_kwargs).to(device)
    if args.split_update:
        base_lrs = [args.actor_lr or args.lr, args.critic_lr or args.lr]
        opts = [torch.optim.Adam(model.actor.parameters(), lr=base_lrs[0], eps=1e-5),
                torch.optim.Adam(model.critic.parameters(), lr=base_lrs[1], eps=1e-5)]
    else:
        base_lrs = [args.lr]
        opts = [torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)]
    start_update = 1
    if ck is not None:
        model.load_state_dict(ck["model"])
        if ck.get("optimizers"):
            for opt, s in zip(opts, ck["optimizers"]):
                opt.load_state_dict(s)
        start_update = ck["global_step"] // (args.num_envs * args.rollout_len) + 1
        print(f"resumed {args.resume}: {ck['global_step']:,} decisions, continuing at update "
              f"{start_update}, optimizer state {'restored' if ck.get('optimizers') else 'fresh'}")
    print(f"device={device} obs_dim={envs.obs_dim} n_actions={envs.n_actions} "
          f"params={sum(p.numel() for p in model.parameters()):,} preset={args.preset}")

    rew_norm = ReturnNormalizer(N, args.gamma) if args.norm_reward else None
    ep_steps, ep_rets, ep_survived = deque(maxlen=100), deque(maxlen=100), deque(maxlen=100)
    num_updates = max(1, args.total_steps // (N * T))
    decay_start = args.lr_schedule_start // (N * T)  # updates before the decay starts
    global_step, t0 = (start_update - 1) * N * T, time.time()
    start_step = global_step
    obs_norms = None

    def save():
        obs_norm = None
        if obs_norms:  # pooled over the envs, for evaluation; tensors keep weights_only loads
            obs_norm = {k: torch.as_tensor(v) if k != "count" else float(v)
                        for k, v in RunningObsNorm.merge(obs_norms).state().items()}
        torch.save({"model": model.state_dict(), "args": vars(args), "obs_dim": envs.obs_dim,
                    "n_actions": envs.n_actions, "global_step": global_step,
                    "model_kwargs": model_kwargs, "obs_norm": obs_norm,
                    "optimizers": [o.state_dict() for o in opts]},
                   os.path.join(run_dir, "ckpt.pt"))

    def step(opt, loss, params):
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        opt.step()

    try:
        for update in range(start_update, num_updates + 1):
            frac = 1.0 - (update - 1 - decay_start) / (num_updates - decay_start)
            for opt, base in zip(opts, base_lrs):
                opt.param_groups[0]["lr"] = base * frac

            # ---- collect rollout (workers run independently, see rollout.py) ----
            data, last_val, episodes, obs_norms = envs.collect(model, T)
            rew = data["rew"]
            if rew_norm is not None:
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
            b_val = val_buf.reshape(-1)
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
                    v_err = (new_val - b_ret[idx]).pow(2)
                    if args.clip_vloss:
                        v_clipped = b_val[idx] + (new_val - b_val[idx]).clamp(-args.clip, args.clip)
                        v_err = torch.max(v_err, (v_clipped - b_ret[idx]).pow(2))
                    v_loss = 0.5 * v_err.mean()
                    ent = entropy.mean()
                    if args.split_update:
                        step(opts[0], pg_loss - args.ent_coef * ent, model.actor.parameters())
                        step(opts[1], args.vf_coef * v_loss, model.critic.parameters())
                    else:
                        step(opts[0], pg_loss + args.vf_coef * v_loss - args.ent_coef * ent,
                             model.parameters())
                    clipfracs.append(((ratio - 1).abs() > args.clip).float().mean().item())

            # ---- logging ----
            elapsed = time.time() - t0
            stats = {
                "charts/ep_survived_steps": np.mean(ep_steps) if ep_steps else float("nan"),
                "charts/ep_return": np.mean(ep_rets) if ep_rets else float("nan"),
                "charts/ep_full_survival_rate": np.mean(ep_survived) if ep_survived else float("nan"),
                "charts/decisions_per_sec": (global_step - start_step) / elapsed,
                "charts/lr": opts[0].param_groups[0]["lr"],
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
                  f"clip {stats['loss/clipfrac']:.2f} | {(global_step - start_step) / elapsed:.0f} dec/s "
                  f"({len(ep_steps)} eps, {elapsed / 3600:.2f} h)", flush=True)
            if update % args.save_every == 0:
                save()
            if args.time_limit and elapsed / 60 >= args.time_limit:
                print(f"time limit of {args.time_limit:.0f} min reached")
                break
    finally:
        save()
        envs.close()
        writer.close()
        print(f"saved {os.path.join(run_dir, 'ckpt.pt')}")


if __name__ == "__main__":
    main()
