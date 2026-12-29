"""Frozen pre-trained networks. They are never trained and never saved with a run."""
import argparse
import os

import torch
import torch.nn.functional as F

from .config import Config

PATCH = 14
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DuneBackbone:
    """Patch features of a frozen DUNE encoder (Sariyildiz et al., CVPR 2025)."""

    def __init__(self, cfg: Config):
        from model.encoder.vision_transformer import get_model  # third_party/dune

        if cfg.image_size % PATCH:
            raise ValueError(f"image_size must be a multiple of {PATCH} for DUNE")
        if not os.path.isfile(cfg.dune_weights):
            raise FileNotFoundError(f"{cfg.dune_weights} is missing, see README.md, step 1")
        # The file also holds the training settings. Allow that one class and no other code.
        with torch.serialization.safe_globals([argparse.Namespace]):
            saved = torch.load(cfg.dune_weights, map_location="cpu", weights_only=True)
        args = saved["args"]
        self.net = get_model(image_size=args.image_size, **{**DUNE_DEFAULTS, **args.enc_args})
        clean = lambda k: k.replace("module.", "").replace("_orig_mod.", "")
        weights = {clean(k): v for k, v in saved["model"].items()}
        self.net.load_state_dict(
            {k[len("encoder.") :]: v for k, v in weights.items() if k.startswith("encoder.")}
        )
        self.net.to(cfg.device).eval().requires_grad_(False)
        self.dim = self.net.embed_dim
        self.side = cfg.image_size // PATCH
        self.mean = torch.tensor(IMAGENET_MEAN, device=cfg.device).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=cfg.device).view(3, 1, 1)

    def __call__(self, images):
        x = (images.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        with torch.autocast(images.device.type, torch.bfloat16, enabled=images.is_cuda):
            return self.net(x)["x_norm_patchtokens"]


# The defaults of EncoderOptions in DUNE's model/options.py. A checkpoint stores what differs.
DUNE_DEFAULTS = dict(
    arch="vit_base", patch_size=PATCH, num_register_tokens=4, layerscale_init=0.0001,
    qkv_bias=True, ln_affine=True,
)  # fmt: skip


class RandomDune:
    """Fixed random patch features. Lets the DUNE code path run without the weights."""

    dim = 64

    def __init__(self, cfg: Config):
        self.side = cfg.image_size // PATCH
        generator = torch.Generator().manual_seed(1)
        weight = torch.randn(self.dim, 3, PATCH, PATCH, generator=generator) / PATCH
        self.weight = weight.to(cfg.device)

    def __call__(self, images):
        x = images.permute(0, 3, 1, 2).float() / 255 - 0.5
        return F.conv2d(x, self.weight, stride=PATCH).flatten(2).transpose(1, 2)


def load_dune(cfg: Config):
    if cfg.dune_weights == "random-debug":
        print("WARNING: random features instead of DUNE. For tests only, not for results.")
        return RandomDune(cfg)
    return DuneBackbone(cfg)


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


def load_vggt(cfg: Config):
    if cfg.vggt_weights == "random-debug":
        print("WARNING: random features instead of VGGT. For tests only, not for results.")
        return RandomBackbone(cfg)
    return VGGTBackbone(cfg)
