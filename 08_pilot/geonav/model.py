"""The policy: early-fusion ResNet9, previous action, GRU, linear actor and critic.

This follows the ChannelCat ResNet9 without SpaceToDepth of Monaci et al. (2507.01667). It is
written from the paper's description, so it is not a copy of the FGPrompt/ZER code.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .env import NUM_ACTIONS


class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.norm1 = nn.GroupNorm(16, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.norm2 = nn.GroupNorm(16, c_out)
        self.skip = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.GroupNorm(16, c_out)
            )

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)))
        return F.relu(self.norm2(self.conv2(y)) + self.skip(x))


class Encoder(nn.Module):
    """Current view and goal are stacked into six channels at the input."""

    def __init__(self, cfg: Config):
        super().__init__()
        c = cfg.base_channels
        self.net = nn.Sequential(
            nn.Conv2d(6, c, 7, 2, 3, bias=False),
            nn.GroupNorm(16, c),
            nn.ReLU(),
            nn.MaxPool2d(3, 2, 1),
            Block(c, c, 1),
            Block(c, 2 * c, 2),
            Block(2 * c, 4 * c, 2),
            Block(4 * c, 8 * c, 2),
        )
        with torch.no_grad():
            shape = self.net(torch.zeros(1, 6, cfg.image_size, cfg.image_size)).shape
        self.map_channels, self.map_size = shape[1], shape[2]

    def forward(self, rgb, goal):
        x = torch.cat([rgb, goal], dim=-1).permute(0, 3, 1, 2).float()
        return self.net((x / 255.0 - 0.5) / 0.25)


class Policy(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.compress = nn.Linear(
            self.encoder.map_channels * self.encoder.map_size**2, cfg.feature_dim
        )
        self.action_embedding = nn.Embedding(NUM_ACTIONS + 1, cfg.action_embedding)
        self.gru = nn.GRU(cfg.feature_dim + cfg.action_embedding, cfg.hidden_dim, cfg.gru_layers)
        self.actor = nn.Linear(cfg.hidden_dim, NUM_ACTIONS)
        self.critic = nn.Linear(cfg.hidden_dim, 1)
        for name, p in self.gru.named_parameters():
            nn.init.orthogonal_(p) if "weight" in name else nn.init.zeros_(p)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, 1.0)
        nn.init.zeros_(self.critic.bias)

    def initial_state(self, n: int, device) -> torch.Tensor:
        return torch.zeros(self.cfg.gru_layers, n, self.cfg.hidden_dim, device=device)

    def forward(self, rgb, goal, previous_action, start, hidden):
        """All inputs are [T, N, ...]. `start` marks the first step of an episode.

        previous_action is 0 at the start of an episode and action + 1 otherwise.
        Returns logits [T, N, A], values [T, N], hidden, and the feature map [T, N, C, h, w]
        that the teacher heads read.
        """
        T, N = rgb.shape[:2]
        fmap = self.encoder(rgb.flatten(0, 1), goal.flatten(0, 1)).unflatten(0, (T, N))
        return (*self.act(fmap, previous_action, start, hidden), fmap)

    def act(self, fmap, previous_action, start, hidden):
        T, N = previous_action.shape
        visual = F.relu(self.compress(fmap.flatten(2)))
        x = torch.cat([visual, self.action_embedding(previous_action)], dim=-1)

        # Run the GRU in one call between steps where any environment restarts.
        cuts = [0] + [t for t in range(1, T) if bool(start[t].any())] + [T]
        outputs = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            hidden = hidden * (~start[a]).to(hidden.dtype).view(1, N, 1)
            y, hidden = self.gru(x[a:b], hidden)
            outputs.append(y)
        y = torch.cat(outputs)
        return self.actor(y).float(), self.critic(y).squeeze(-1).float(), hidden
