"""The geometric teachers. Used in training only and never saved with the deployed policy.

Every teacher reads the same two things: the feature map of the vision network and the policy's
memory (the GRU output). The memory is built from images and past actions only, so no teacher can
read the robot's true position. Each `loss` returns its parts by name, and ppo.py scales them.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import load_vggt
from .config import Config
from .geometry import DEPTH_EDGES, DEPTH_GRID, REACH_GRID


def _trunk(channels):
    return nn.Sequential(nn.Conv2d(channels, 256, 1), nn.GroupNorm(16, 256), nn.ReLU())


class Readout(nn.Module):
    """Feature map and memory to a vector. The same for every teacher that predicts numbers."""

    def __init__(self, cfg: Config, channels: int, map_size: int, outputs: int):
        super().__init__()
        self.see = nn.Sequential(_trunk(channels), nn.Flatten())
        self.join = nn.Linear(256 * map_size**2 + cfg.hidden_dim, 256)
        self.out = nn.Linear(256, outputs)

    def forward(self, fmap, memory):
        return self.out(F.relu(self.join(torch.cat([self.see(fmap), memory], 1)))).float()


class DepthTeacher(nn.Module):
    """Classify coarse depth, the best RGB task of Desai and Lee (WACV 2021)."""

    def __init__(self, cfg: Config, channels: int, map_size: int):
        super().__init__()
        self.classes = len(DEPTH_EDGES) + 1
        self.read = Readout(cfg, channels, map_size, self.classes * DEPTH_GRID**2)

    def targets(self, rgb, goal, labels):
        return {"depth": labels["depth"]}

    def loss(self, fmap, memory, targets):
        logits = self.read(fmap, memory).view(-1, self.classes)
        target = targets["depth"].reshape(-1)
        total = F.cross_entropy(logits, target, ignore_index=-1, reduction="sum")
        return {"depth": total / (target >= 0).sum().clamp(min=1)}


class PoseTeacher(nn.Module):
    """Predict where the goal photo was taken from, relative to the agent.

    Following DEBiT, the pose terms count only when enough of the goal image is visible.
    """

    def __init__(self, cfg: Config, channels: int, map_size: int):
        super().__init__()
        self.threshold = cfg.visibility_threshold
        self.read = Readout(cfg, channels, map_size, 6)

    def targets(self, rgb, goal, labels):
        return {"pose": labels["pose"]}

    def loss(self, fmap, memory, targets):
        prediction, target = self.read(fmap, memory), targets["pose"]
        seen = (target[:, 5] > self.threshold).float()
        error = (prediction - target).abs()
        pose = error[:, :3].sum(1) + error[:, 3:5].sum(1)
        return {"pose": error[:, 5].mean() + (pose * seen).sum() / seen.sum().clamp(min=1)}


class ReachTeacher(nn.Module):
    """Predict which floor ahead the agent can walk to, also where furniture hides it."""

    def __init__(self, cfg: Config, channels: int, map_size: int):
        super().__init__()
        self.read = Readout(cfg, channels, map_size, REACH_GRID**2)

    def targets(self, rgb, goal, labels):
        return {"reach": labels["reach"]}

    def loss(self, fmap, memory, targets):
        logits = self.read(fmap, memory)
        return {"reach": F.binary_cross_entropy_with_logits(logits, targets["reach"].flatten(1))}


class PathTeacher(nn.Module):
    """Predict the walking distance to the goal in metres, after Desai and Lee (WACV 2021).

    The loss is theirs. Their head also receives the goal's coordinates, which an image-goal agent
    does not have. Before the goal has been seen, the best this one can do is an average guess.
    """

    def __init__(self, cfg: Config, channels: int, map_size: int):
        super().__init__()
        self.read = Readout(cfg, channels, map_size, 1)

    def targets(self, rgb, goal, labels):
        return {"path": labels["path"]}

    def loss(self, fmap, memory, targets):
        return {"path": F.mse_loss(self.read(fmap, memory).squeeze(1), targets["path"])}


class RouteTeacher(nn.Module):
    """The proposed teacher: where the goal is, which floor can be reached, how long the walk is.

    It never says which action is best. That would be imitation learning, not geometry.
    """

    def __init__(self, cfg: Config, channels: int, map_size: int):
        super().__init__()
        parts = (PoseTeacher, ReachTeacher, PathTeacher)
        self.parts = nn.ModuleList(part(cfg, channels, map_size) for part in parts)

    def targets(self, rgb, goal, labels):
        return {k: v for p in self.parts for k, v in p.targets(rgb, goal, labels).items()}

    def loss(self, fmap, memory, targets):
        return {k: v for p in self.parts for k, v in p.loss(fmap, memory, targets).items()}


class VGGTTeacher(nn.Module):
    """Match the patch features of a frozen VGGT that sees the current view and the goal."""

    def __init__(self, cfg: Config, channels: int, map_size: int, backbone=None):
        super().__init__()
        self.cfg = cfg
        # Kept in a list so the frozen network is not a submodule: it must not be saved,
        # counted or optimised.
        self._backbone = [backbone if backbone is not None else load_vggt(cfg)]
        self.trunk = _trunk(channels)
        self.recall = nn.Linear(cfg.hidden_dim, 256)
        self.out = nn.Sequential(
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.Conv2d(256, self._backbone[0].dim, 1)
        )

    @torch.no_grad()
    def targets(self, rgb, goal, labels):
        parts = [
            self._backbone[0](r, g)
            for r, g in zip(rgb.split(self.cfg.vggt_batch), goal.split(self.cfg.vggt_batch))
        ]
        features = F.adaptive_avg_pool2d(torch.cat(parts).float(), self.cfg.vggt_grid)
        # Raw tokens share a large common component, which would make the cosine loss trivial.
        mean = features.mean((0, 2, 3), keepdim=True)
        std = features.std((0, 2, 3), keepdim=True)
        return {"features": (features - mean) / (std + 1e-6)}

    def loss(self, fmap, memory, targets):
        x = self.trunk(fmap) + self.recall(memory)[:, :, None, None]
        x = F.interpolate(x, size=self.cfg.vggt_grid, mode="bilinear")
        match = F.cosine_similarity(self.out(x).float(), targets["features"], dim=1)
        return {"vggt": 1 - match.mean()}


TEACHERS = {
    "depth": DepthTeacher,
    "path": PathTeacher,
    "pose": PoseTeacher,
    "reach": ReachTeacher,
    "route": RouteTeacher,
    "vggt": VGGTTeacher,
}


def shuffle(targets: dict, generator: torch.Generator) -> dict:
    """Give every frame the target of another frame. No frame keeps its own."""
    n = len(next(iter(targets.values())))
    order = torch.randperm(n, generator=generator)
    source = torch.empty_like(order)
    source[order] = order.roll(1)
    return {k: v[source.to(v.device)] for k, v in targets.items()}
