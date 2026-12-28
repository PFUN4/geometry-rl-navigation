"""The geometric teachers. Used in training only and never saved with the deployed policy.

Every teacher reads the same feature map (the encoder output, before the GRU and the previous
action), supervises the same frames and adds one scalar loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .geometry import DEPTH_EDGES, DEPTH_GRID


def _trunk(channels):
    return nn.Sequential(nn.Conv2d(channels, 256, 1), nn.GroupNorm(16, 256), nn.ReLU())


class DepthTeacher(nn.Module):
    """Classify coarse depth, the best RGB task of Desai and Lee (WACV 2021).

    The target and the cross-entropy loss are theirs. Their head also reads the GRU state. Ours
    does not, because every teacher here must read the same visual features and nothing else.
    """

    def __init__(self, cfg: Config, channels: int, map_size: int):
        super().__init__()
        self.net = nn.Sequential(
            _trunk(channels), nn.Flatten(), nn.Linear(256 * map_size**2, 256), nn.ReLU()
        )
        self.classes = len(DEPTH_EDGES) + 1
        self.out = nn.Linear(256, self.classes * DEPTH_GRID**2)

    def targets(self, rgb, goal, labels):
        return {"depth": labels["depth"]}

    def loss(self, fmap, targets):
        logits = self.out(self.net(fmap)).float().view(-1, self.classes)
        target = targets["depth"].reshape(-1)
        total = F.cross_entropy(logits, target, ignore_index=-1, reduction="sum")
        return total / (target >= 0).sum().clamp(min=1)


class PoseTeacher(nn.Module):
    """Predict where the goal photo was taken from, relative to the agent.

    Following DEBiT, the pose terms count only when enough of the goal image is visible.
    """

    def __init__(self, cfg: Config, channels: int, map_size: int):
        super().__init__()
        self.threshold = cfg.visibility_threshold
        self.net = nn.Sequential(
            _trunk(channels), nn.Flatten(), nn.Linear(256 * map_size**2, 256), nn.ReLU()
        )
        self.out = nn.Linear(256, 6)

    def targets(self, rgb, goal, labels):
        return {"pose": labels["pose"]}

    def loss(self, fmap, targets):
        prediction, target = self.out(self.net(fmap)).float(), targets["pose"]
        seen = (target[:, 5] > self.threshold).float()
        error = (prediction - target).abs()
        pose = error[:, :3].sum(1) + error[:, 3:5].sum(1)
        return error[:, 5].mean() + (pose * seen).sum() / seen.sum().clamp(min=1)


class PathTeacher(nn.Module):
    """Predict the walking distance to the goal in metres, after Desai and Lee (WACV 2021).

    The loss is theirs. Their head also receives the goal's coordinates, which an image-goal agent
    does not have, so when the goal is out of view the best this one can do is an average guess.
    """

    def __init__(self, cfg: Config, channels: int, map_size: int):
        super().__init__()
        self.net = nn.Sequential(
            _trunk(channels), nn.Flatten(), nn.Linear(256 * map_size**2, 256), nn.ReLU()
        )
        self.out = nn.Linear(256, 1)

    def targets(self, rgb, goal, labels):
        return {"path": labels["path"]}

    def loss(self, fmap, targets):
        return F.mse_loss(self.out(self.net(fmap)).float().squeeze(1), targets["path"])


class VGGTTeacher(nn.Module):
    """Match the patch features of a frozen VGGT that sees the current view and the goal."""

    def __init__(self, cfg: Config, channels: int, map_size: int, backbone=None):
        super().__init__()
        self.cfg = cfg
        # Kept in a list so the frozen network is not a submodule: it must not be saved,
        # counted or optimised.
        self._backbone = [backbone if backbone is not None else load_backbone(cfg)]
        self.trunk = _trunk(channels)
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

    def loss(self, fmap, targets):
        x = F.interpolate(self.trunk(fmap), size=self.cfg.vggt_grid, mode="bilinear")
        return 1 - F.cosine_similarity(self.out(x).float(), targets["features"], dim=1).mean()


class VGGTBackbone:
    """Patch tokens of the current view from VGGT's alternating-attention trunk."""

    dim = 2048  # frame and global tokens, 1024 each

    def __init__(self, cfg: Config):
        from vggt.models.vggt import VGGT

        if cfg.vggt_image_size % 14:
            raise ValueError("vggt_image_size must be a multiple of 14")
        self.cfg = cfg
        # Only the trunk is used, so the depth, point and tracking heads are dropped.
        self.trunk = VGGT.from_pretrained(cfg.vggt_weights).aggregator.to(cfg.device).eval()
        self.trunk.requires_grad_(False)

    def __call__(self, rgb, goal):
        size = self.cfg.vggt_image_size
        frames = [rgb, goal] if self.cfg.vggt_pair else [rgb]
        images = torch.stack(frames, 1).float().div(255).permute(0, 1, 4, 2, 3)  # [B, S, 3, H, W]
        images = F.interpolate(images.flatten(0, 1), size=(size, size), mode="bicubic")
        images = images.clamp(0, 1).unflatten(0, (len(rgb), len(frames)))
        with torch.autocast(rgb.device.type, dtype=torch.bfloat16):
            layers, first_patch = self.trunk(images)
        tokens = layers[self.cfg.vggt_layer]
        if tokens is None:
            kept = [i for i, x in enumerate(layers) if x is not None]
            raise ValueError(f"VGGT only returns layers {kept}, not {self.cfg.vggt_layer}")
        tokens = tokens[:, 0, first_patch:]  # frame 0 is the current view
        side = size // 14
        return tokens.transpose(1, 2).unflatten(2, (side, side))


class RandomBackbone:
    """Fixed random features. Lets the VGGT code path run without the 1B model."""

    dim = 64

    def __init__(self, cfg: Config):
        generator = torch.Generator().manual_seed(0)
        self.weight = torch.randn(self.dim, 6, 14, 14, generator=generator).to(cfg.device) / 32

    def __call__(self, rgb, goal):
        x = torch.cat([rgb, goal], -1).permute(0, 3, 1, 2).float() / 255 - 0.5
        return F.conv2d(x, self.weight, stride=14).tanh()


def load_backbone(cfg: Config):
    if cfg.vggt_weights == "random-debug":
        print("WARNING: random features instead of VGGT. For tests only, not for results.")
        return RandomBackbone(cfg)
    return VGGTBackbone(cfg)


TEACHERS = {
    "depth": DepthTeacher,
    "path": PathTeacher,
    "pose": PoseTeacher,
    "vggt": VGGTTeacher,
}


def shuffle(targets: dict, generator: torch.Generator) -> dict:
    """Give every frame the target of another frame. No frame keeps its own."""
    n = len(next(iter(targets.values())))
    order = torch.randperm(n, generator=generator)
    source = torch.empty_like(order)
    source[order] = order.roll(1)
    return {k: v[source.to(v.device)] for k, v in targets.items()}
