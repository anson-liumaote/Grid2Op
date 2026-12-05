"""Actor-critic network shared by training (GPU), rollout workers (CPU) and evaluation."""
import numpy as np
import torch.nn as nn
from torch.distributions import Categorical


def layer(i, o, std=np.sqrt(2)):
    l = nn.Linear(i, o)
    nn.init.orthogonal_(l.weight, std)
    nn.init.zeros_(l.bias)
    return l


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=512):
        super().__init__()
        self.actor = nn.Sequential(
            layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
            layer(hidden, n_actions, std=0.01))
        self.critic = nn.Sequential(
            layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
            layer(hidden, 1, std=1.0))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def act(self, obs, action=None, deterministic=False):
        dist = Categorical(logits=self.actor(obs))
        if action is None:
            action = dist.probs.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.value(obs)
