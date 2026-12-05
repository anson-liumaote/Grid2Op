"""Grid2Op 36-substation environment wrapper (rollout.py runs it in worker processes).

Environment: l2rpn_neurips_2020_track1_small (36 substations, 59 lines, 22 gens, 37 loads).
"""
import os
import warnings

import numpy as np

ENV_NAME = "l2rpn_neurips_2020_track1_small"
# Uncompressed copy of the dataset made by make_csv_dataset.py; used instead of ENV_NAME when
# it exists (same data, but an episode reset no longer spends its time decompressing bz2).
CSV_DATASET = os.path.expanduser(os.path.join("~", "data_grid2op", ENV_NAME + "_csv"))

ACTION_SETS = {
    # 119 actions: do-nothing + connect/disconnect each of the 59 lines
    "line": ["set_line_status_simple"],
    # 66,929 actions: the above + every unitary substation bus reconfiguration
    "full": ["set_line_status_simple", "set_bus"],
    # "rl2grid": RL2Grid's ranked topology actions for bus36-MO-v0 (same grid), see below
}

# RL2Grid (arXiv 2503.23101, MIT license, data/RL2Grid_LICENSE) ranked all 66,978 topology
# actions of this grid by survival rate. We keep the first 1829 (difficulty levels 0-2).
# Difficulty 0 = 50 actions: do-nothing (index 0), 48 bus changes at substation 16, 1 at sub 26.
RL2GRID_ACTIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "data", "rl2grid_bus36-MO-v0_actions.npz")
RL2GRID_DIFFICULTY_SIZES = [50, 302, 1829]

HEURISTICS = ("idle", "recovery")
REWARDS = ("l2rpn", "rl2grid")


def featurize(obs):
    """Grid2Op observation -> flat float32 vector with roughly unit-scale entries."""
    feats = [
        np.clip(obs.rho, 0.0, 2.0),
        obs.line_status.astype(np.float32),
        obs.timestep_overflow / 3.0,
        obs.topo_vect - 1.0,  # -2: disconnected, 0: bus 1, 1: bus 2
        obs.gen_p / np.maximum(obs.gen_pmax, 1.0),
        obs.load_p / 100.0,
        obs.p_or / 100.0,
        np.clip(obs.time_before_cooldown_line, 0, 12) / 12.0,
        np.clip(obs.time_before_cooldown_sub, 0, 12) / 12.0,
        (np.clip(obs.time_next_maintenance, -1, 288) + 1.0) / 289.0,
        [
            np.sin(2 * np.pi * obs.hour_of_day / 24.0),
            np.cos(2 * np.pi * obs.hour_of_day / 24.0),
            obs.day_of_week / 6.0,
            (obs.month - 1) / 11.0,
        ],
    ]
    return np.clip(np.concatenate([np.asarray(f, dtype=np.float32) for f in feats]), -5.0, 5.0)


class GridEnv:
    """Single environment with a discrete action space.

    If rho_threshold > 0, the agent is only queried when the grid is "in danger"
    (max line loading >= rho_threshold). Otherwise a heuristic plays the safe steps:
      - "idle":     do nothing (RL2Grid "I")
      - "recovery": reconnect a disconnected line whose cooldown is over; else move the
                    elements of the most-changed substation back to bus 1 (one substation
                    per step); else do nothing (RL2Grid "R")

    Reward:
      - "l2rpn":   L2RPNReward (line margins, scaled to [0, 1] per step); the rewards of the
                   heuristic's steps are summed into the agent's last decision
      - "rl2grid": RL2Grid's reward (rewards.py: +1 per step, penalties for overloads,
                   disconnected lines and failure); as in RL2Grid the agent only receives the
                   reward of its own step, not those of the heuristic's steps
    """

    def __init__(self, action_set="line", rho_threshold=0.95, heuristic="idle", difficulty=0,
                 reward="l2rpn", seed=0, env_name=ENV_NAME):
        warnings.filterwarnings("ignore")
        import grid2op
        from grid2op.gym_compat import DiscreteActSpace
        from grid2op.Reward import L2RPNReward
        from lightsim2grid import LightSimBackend

        source = CSV_DATASET if env_name == ENV_NAME and os.path.isdir(CSV_DATASET) else env_name
        if reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}")
        self.reward = reward
        if reward == "rl2grid":
            from rewards import CombinedReward, add_rl2grid_rewards
            self.env = grid2op.make(source, backend=LightSimBackend(), reward_class=CombinedReward)
            add_rl2grid_rewards(self.env)
        else:
            self.env = grid2op.make(source, backend=LightSimBackend(), reward_class=L2RPNReward)
        self.env.seed(seed)
        # read the scenario files lazily in 100-step chunks: less to read (and, without the
        # CSV copy, to decompress) at each reset; does not change the simulation
        self.env.chronics_handler.set_chunk_size(100)
        self.rng = np.random.default_rng(seed)
        self.n_chronics = len(self.env.chronics_handler.subpaths)
        if action_set == "rl2grid":
            if env_name != ENV_NAME:
                raise ValueError(f"the rl2grid action set was built for {ENV_NAME}")
            n = RL2GRID_DIFFICULTY_SIZES[difficulty]
            actions = np.load(RL2GRID_ACTIONS)["actions"][:n].astype(np.float32)
            self.conv = DiscreteActSpace(self.env.action_space, action_list=actions)
        else:
            self.conv = DiscreteActSpace(self.env.action_space, attr_to_keep=ACTION_SETS[action_set])
        if heuristic not in HEURISTICS:
            raise ValueError(f"heuristic must be one of {HEURISTICS}")
        self.n_actions = int(self.conv.n)
        self.do_nothing = self.env.action_space({})
        self.rho_threshold = rho_threshold
        self.heuristic = heuristic
        self.sub_slices = np.split(np.arange(self.env.dim_topo), np.cumsum(self.env.sub_info)[:-1])
        # L2RPNReward is in [0, n_line]; RL2Grid's reward is used unscaled
        self.reward_scale = 1.0 / self.env.n_line if reward == "l2rpn" else 1.0
        self.obs_dim = featurize(self.env.reset()).shape[0]

    def reset(self, chronic_id=None):
        if chronic_id is None:
            chronic_id = int(self.rng.integers(self.n_chronics))
        self.env.set_id(chronic_id)
        obs = self.obs = self.env.reset()
        self.ep_steps, self.ep_return, self.ep_decisions, self.ep_heuristic = 0, 0.0, 0, 0
        return featurize(obs)

    def _heuristic_action(self, obs):
        if self.heuristic == "idle":
            return self.do_nothing
        reconnectable = np.flatnonzero(~obs.line_status & (obs.time_before_cooldown_line == 0))
        if reconnectable.size:
            self.ep_heuristic += 1
            return self.env.action_space({"set_line_status": [(int(reconnectable[0]), 1)]})
        on_bus2 = np.array([(obs.topo_vect[s] == 2).sum() for s in self.sub_slices])
        on_bus2[obs.time_before_cooldown_sub > 0] = 0
        if on_bus2.max() > 0:
            sub = int(on_bus2.argmax())
            # 1 = move to bus 1, 0 = leave untouched (also leaves disconnected ends alone)
            conf = (obs.topo_vect[self.sub_slices[sub]] == 2).astype(int)
            self.ep_heuristic += 1
            return self.env.action_space({"set_bus": {"substations_id": [(sub, conf)]}})
        return self.do_nothing

    def _sim_step(self, act):
        obs, r, done, info = self.env.step(act)
        r = float(r) * self.reward_scale
        self.ep_steps += 1
        self.ep_return += r
        return obs, r, done

    def _safe(self, obs):
        return self.rho_threshold > 0 and obs.rho.max() < self.rho_threshold

    def step(self, action):
        # The first observation after reset is usually safe: the agent is not in control
        # there (as in RL2Grid), so its action is replaced by the heuristic's.
        if self._safe(self.obs):
            act = self._heuristic_action(self.obs)
        else:
            self.ep_decisions += 1
            act = self.conv.from_gym(int(action))
        obs, reward, done = self._sim_step(act)
        while not done and self._safe(obs):
            obs, r, done = self._sim_step(self._heuristic_action(obs))
            if self.reward == "l2rpn":
                reward += r
        self.obs = obs
        info = {}
        if done:
            info["episode"] = {
                "steps": self.ep_steps,  # simulator steps survived (max 8062)
                "return": self.ep_return,
                "decisions": self.ep_decisions,
                "heuristic_actions": self.ep_heuristic,  # non-noop actions played by the heuristic
                "max_steps": int(self.env.max_episode_duration()),
            }
        return featurize(obs), reward, done, info
