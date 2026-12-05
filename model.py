"""Actor-critic network shared by training (GPU), rollout workers (CPU) and evaluation."""
import numpy as np
import torch.nn as nn
from torch.distributions import Categorical

INITS = ("orthogonal", "xavier")


def layer(i, o, init="orthogonal", gain=np.sqrt(2)):
    l = nn.Linear(i, o)
    if init == "xavier":
        nn.init.xavier_uniform_(l.weight, gain=gain)
    else:
        nn.init.orthogonal_(l.weight, gain)
    nn.init.zeros_(l.bias)
    return l


def mlp(in_dim, sizes, out_dim, init, out_gain):
    # hidden-layer gain: CleanRL's sqrt(2) for orthogonal init, RL2Grid's tanh gain for xavier
    gain = nn.init.calculate_gain("tanh") if init == "xavier" else np.sqrt(2)
    layers, prev = [], in_dim
    for size in sizes:
        layers += [layer(prev, size, init, gain), nn.Tanh()]
        prev = size
    layers.append(layer(prev, out_dim, init, out_gain))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Separate tanh MLPs for the policy and the value.

    Defaults (both [hidden, hidden], orthogonal init) are the original setup. RL2Grid's is
    actor [256, 128, 64], critic [512, 256, 128], xavier-uniform init with its output gains
    (leaky_relu gain for the actor's logits, 1 for the value).
    """

    def __init__(self, obs_dim, n_actions, hidden=512, actor_layers=None, critic_layers=None,
                 init="orthogonal"):
        super().__init__()
        if init not in INITS:
            raise ValueError(f"init must be one of {INITS}")
        actor_layers = list(actor_layers or [hidden, hidden])
        critic_layers = list(critic_layers or [hidden, hidden])
        actor_gain = nn.init.calculate_gain("leaky_relu") if init == "xavier" else 0.01
        self.actor = mlp(obs_dim, actor_layers, n_actions, init, actor_gain)
        self.critic = mlp(obs_dim, critic_layers, 1, init, 1.0)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def act(self, obs, action=None, deterministic=False):
        dist = Categorical(logits=self.actor(obs))
        if action is None:
            action = dist.probs.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.value(obs)


class RunningObsNorm:
    """gymnasium.wrappers.NormalizeObservation: running mean/var, (x - mean) / sqrt(var + eps).

    As in RL2Grid each env keeps its own statistics and updates them on every observation it
    returns (resets included).
    """

    def __init__(self, dim, eps=1e-8):
        self.mean, self.var, self.count, self.eps = np.zeros(dim), np.ones(dim), 1e-4, eps

    def update(self, x):
        delta, tot = x - self.mean, self.count + 1
        self.mean = self.mean + delta / tot
        self.var = (self.var * self.count + delta**2 * self.count / tot) / tot
        self.count = tot

    def __call__(self, x, update=True):
        if update:
            self.update(x)
        return ((x - self.mean) / np.sqrt(self.var + self.eps)).astype(np.float32)

    def state(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    @classmethod
    def from_state(cls, s):
        n = cls(len(s["mean"]))
        n.mean, n.var, n.count = np.asarray(s["mean"]), np.asarray(s["var"]), s["count"]
        return n

    @classmethod
    def merge(cls, states):
        """Pool several envs' statistics (parallel mean/variance), e.g. for evaluation."""
        n = cls.from_state(states[0])
        for s in states[1:]:
            delta, tot = s["mean"] - n.mean, n.count + s["count"]
            m2 = n.var * n.count + s["var"] * s["count"] + delta**2 * n.count * s["count"] / tot
            n.mean, n.var, n.count = n.mean + delta * s["count"] / tot, m2 / tot, tot
        return n
