"""RL2Grid's training reward (arXiv 2503.23101), ported from its env/reward.py and env/utils.py
(MIT license, data/RL2Grid_LICENSE).

    reward = 1.0 * flat(+1 per step) + 1.0 * overload + 0.5 * redispatch cost

The weights are the ones in RL2Grid's code (the paper states 0.5 for the overload term).
"""
import numpy as np
from grid2op.dtypes import dt_float
from grid2op.Reward import CombinedReward, FlatReward, RedispReward
from grid2op.Reward.baseReward import BaseReward


class FlatRewardv1(FlatReward):
    def __init__(self, per_timestep=1, logger=None):
        super().__init__(per_timestep, logger)
        self.reward_min = dt_float(-5.0)


class OverloadReward(BaseReward):
    """Penalty for overloaded and disconnected lines; -5 on an error or an invalid action."""

    def __init__(self, logger=None):
        super().__init__(logger=logger)
        self.penalty = dt_float(-1.0)
        self.min_reward = dt_float(-5.0)

    def __call__(self, action, env, has_error, is_done, is_illegal, is_ambiguous):
        if has_error or is_illegal or is_ambiguous:
            return self.min_reward
        ampere_flows = np.abs(env.backend.get_line_flow(), dtype=dt_float)
        thermal_limits = np.abs(env.get_thermal_limit(), dtype=dt_float)
        margin = np.divide(thermal_limits - ampere_flows, thermal_limits + 1e-10)
        norm = env.current_obs.n_line * 0.1
        penalty_disconnection = self.penalty * np.sum(~env.current_obs.line_status) / norm
        penalty_overload = margin[margin < 0].sum() / norm
        return dt_float(penalty_overload + penalty_disconnection)


class RedispRewardv1(RedispReward):
    """Cost of losses, redispatching and storage, normalized; -1 on an error or invalid action."""

    def __call__(self, action, env, has_error, is_done, is_illegal, is_ambiguous):
        if has_error or is_illegal or is_ambiguous:
            return dt_float(-1.0)
        gen_p, *_ = env.backend.generators_info()
        load_p, *_ = env.backend.loads_info()
        hours = env.delta_time_seconds / 3600.0
        losses = (gen_p.sum() - load_p.sum()) * hours
        marginal_cost = np.max(env.gen_cost_per_MW[env._gen_activeprod_t > 0.0])
        redisp_cost = self._alpha_redisp * np.abs(env._actual_dispatch).sum() * marginal_cost * hours
        c_storage = np.abs(env._storage_power).sum() * marginal_cost * hours
        regret = losses * marginal_cost + redisp_cost + c_storage
        return dt_float(-regret / self.max_regret)


def add_rl2grid_rewards(g2op_env):
    """Fill the CombinedReward of an env made with reward_class=CombinedReward."""
    cr = g2op_env.get_reward_instance()
    cr.addReward("FlatReward", FlatRewardv1(per_timestep=1), 1.0)
    cr.addReward("redispatchReward", RedispRewardv1(), 0.5)
    cr.addReward("overloadReward", OverloadReward(), 1.0)
    cr.initialize(g2op_env)


__all__ = ["CombinedReward", "add_rl2grid_rewards"]
