"""The policy: a vision network, the previous action, a GRU, and a linear actor and critic.

Two vision networks can be chosen with `network`:

resnet  The ChannelCat ResNet9 without SpaceToDepth of Monaci et al. (2507.01667), trained from
        scratch. Written from the paper's description, so not a copy of the FGPrompt/ZER code.
dune    A frozen DUNE ViT-Small and a small trainable part that compares the view with the goal.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import load_dune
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

    def look(self, images):
        """Nothing is frozen here, so the images themselves are kept for the update."""
        return images

    def forward(self, view, goal):
        x = torch.cat([view, goal], dim=-1).permute(0, 3, 1, 2).float()
        return self.net((x / 255.0 - 0.5) / 0.25)


class CompareBlock(nn.Module):
    """Every patch of the view looks at all patches of the goal photo."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm_view, self.norm_goal = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )

    def forward(self, view, goal):
        goal = self.norm_goal(goal)
        view = view + self.attention(self.norm_view(view), goal, goal, need_weights=False)[0]
        return view + self.mlp(view)


class DuneEncoder(nn.Module):
    """Frozen DUNE patch features of both images, then trainable layers that compare them."""

    def __init__(self, cfg: Config, backbone=None):
        super().__init__()
        # In a list so that it is not a submodule: it is never trained, counted or saved.
        self._backbone = [backbone if backbone is not None else load_dune(cfg)]
        d, side = cfg.fusion_dim, self._backbone[0].side
        self.side = side
        self.project = nn.Linear(self._backbone[0].dim, d)
        self.position = nn.Parameter(0.02 * torch.randn(1, side * side, d))
        self.blocks = nn.ModuleList(
            CompareBlock(d, cfg.fusion_heads) for _ in range(cfg.fusion_blocks)
        )
        self.reduce = nn.Sequential(nn.Conv2d(d, d, 3, 2, 1), nn.GroupNorm(16, d), nn.ReLU())
        self.map_channels, self.map_size = d, (side + 1) // 2

    @torch.no_grad()
    def look(self, images):
        """[B, H, W, 3] images to [B, patches, dim]. Done once per image, not once per epoch."""
        tokens = self._backbone[0](images)
        return tokens.half() if tokens.is_cuda else tokens.float()

    def forward(self, view, goal):
        dtype = self.project.weight.dtype
        x = self.project(view.to(dtype)) + self.position
        g = self.project(goal.to(dtype)) + self.position
        for block in self.blocks:
            x = block(x, g)
        return self.reduce(x.transpose(1, 2).unflatten(2, (self.side, self.side)))


ENCODERS = {"resnet": Encoder, "dune": DuneEncoder}


class Policy(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = ENCODERS[cfg.network](cfg)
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

    def look(self, images):
        """The frozen part of the vision network. `forward` takes its output for both images."""
        return self.encoder.look(images)

    def forward(self, view, goal, previous_action, start, hidden):
        """All inputs are [T, N, ...]. `start` marks the first step of an episode.

        previous_action is 0 at the start of an episode and action + 1 otherwise.
        Returns logits [T, N, A], values [T, N], hidden, and what the teacher heads read: the
        feature map [T, N, C, h, w] and the memory [T, N, H].
        """
        T, N = view.shape[:2]
        fmap = self.encoder(view.flatten(0, 1), goal.flatten(0, 1)).unflatten(0, (T, N))
        logits, value, hidden, memory = self.act(fmap, previous_action, start, hidden)
        return logits, value, hidden, fmap, memory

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
        return self.actor(y).float(), self.critic(y).squeeze(-1).float(), hidden, y
