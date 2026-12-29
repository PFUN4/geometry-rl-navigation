"""What does frozen DUNE already know, and what could a teacher add? No PPO is involved.

python -m geonav probe --train scenes/train.txt --val scenes/val.txt --out runs/probe.json

Each teacher's target is predicted three times, always with that teacher's own loss:

guess   one constant answer. It never looks at the images.
read    a linear readout of the frozen DUNE features: what DUNE already states openly.
learn   the policy's trainable vision layers on top of frozen DUNE, trained on these labels:
        what a teacher could add without touching DUNE.

"Explained" is the share of the constant guess's error that disappears, measured in buildings that
were not used for training. 0% is no better than guessing and 100% is perfect. The gap is learn
minus read. The teacher idea needs a clear gap for the route targets and a high "read" for depth.
"""
import argparse
import copy
import functools
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config, parse_overrides
from .geometry import DEPTH_EDGES
from .model import DuneEncoder
from .probe_env import ProbeEnv
from .teachers import TEACHERS
from .train import read_scenes
from .vec import VecEnv

TARGETS = {"depth": "Depth", "pose": "Goal position", "reach": "Reachable floor",
           "path": "Walking distance"}  # fmt: skip
READERS = ("guess", "read", "learn")


class Constant(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.answer = nn.Parameter(torch.zeros(outputs))

    def forward(self, tokens, memory):
        return self.answer.repeat(len(tokens[0]), 1)


class Linear(nn.Module):
    """Linear from end to end: average neighbouring patches, project each, join all."""

    def __init__(self, dim, side, outputs, width=16):
        super().__init__()
        self.side, self.pooled = side, min(side, 8)
        self.each = nn.Linear(dim, width)
        self.out = nn.Linear(2 * width * self.pooled**2, outputs)

    def forward(self, tokens, memory):
        parts = []
        for x in tokens:
            grid = x.float().transpose(1, 2).unflatten(2, (self.side, self.side))
            grid = F.adaptive_avg_pool2d(grid, self.pooled).flatten(2).transpose(1, 2)
            parts.append(self.each(grid).flatten(1))
        return self.out(torch.cat(parts, 1))


class Learned(nn.Module):
    """The policy's own trainable vision layers and the teacher's own head, without memory."""

    def __init__(self, cfg, backbone, name):
        super().__init__()
        self.encoder = DuneEncoder(cfg, backbone)
        teacher = TEACHERS[name](cfg, self.encoder.map_channels, self.encoder.map_size)
        self.head, self.hidden = teacher.read, cfg.hidden_dim

    def forward(self, tokens, memory):
        fmap = self.encoder(*tokens)
        return self.head(fmap, fmap.new_zeros(len(fmap), self.hidden))


def collect(cfg, scenes, total, workers, seed, look) -> dict:
    """`total` pairs spread evenly over the buildings, as DUNE features and labels."""
    each = max(2, round(total / len(scenes)))
    workers = min(workers, len(scenes))
    envs = VecEnv([functools.partial(ProbeEnv, cfg, scenes, i) for i in range(workers)])
    parts, building = [], []
    try:
        for first in range(0, len(scenes), workers):
            group = list(enumerate(scenes))[first : first + workers]
            for w, (i, scene) in enumerate(group):
                envs.send(w, "draw", (scene, each, seed * 100_003 + i))
            for w, (i, scene) in enumerate(group):
                rows = envs.receive(w)
                if not rows:
                    print(f"skipped, too small: {scene}")
                    continue
                rows = {k: torch.from_numpy(v) for k, v in rows.items()}
                for k in ("rgb", "goal"):
                    images = rows.pop(k).to(cfg.device)
                    rows[k] = torch.cat([look(x).cpu() for x in images.split(64)])
                parts.append(rows)
                building += [i] * len(rows["rgb"])
    finally:
        envs.close()
    data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    data["building"] = torch.tensor(building)
    return data


def batch_of(data, index, device):
    return {k: v[index].to(device, non_blocking=True) for k, v in data.items()}


def loss_of(teacher, batch):
    (loss,) = teacher.loss(
        (batch["rgb"], batch["goal"]), None, teacher.targets(None, None, batch)
    ).values()
    return loss


@torch.no_grad()
def mean_loss(teacher, data, index, device, size=256) -> float:
    """Averaged over batches by their number of rows."""
    chunks = index.split(size)
    losses = [loss_of(teacher, batch_of(data, c, device)).item() * len(c) for c in chunks]
    return sum(losses) / len(index)


def fit(cfg, backbone, name, reader, data, seed, epochs, size):
    """Train one readout. The best epoch is chosen on training buildings that were held back."""
    torch.manual_seed(seed)
    # A small throw-away map: only the teacher's loss is used, its head is replaced.
    teacher = TEACHERS[name](cfg, 16, 1)
    outputs = teacher.read.out.out_features
    teacher.read = {
        "guess": lambda: Constant(outputs),
        "read": lambda: Linear(backbone.dim, backbone.side, outputs),
        "learn": lambda: Learned(cfg, backbone, name),
    }[reader]()
    teacher.to(cfg.device)
    lr = {"guess": 0.05, "read": 1e-3, "learn": 3e-4}[reader]
    optimizer = torch.optim.AdamW(teacher.parameters(), lr, weight_decay=0.01)
    held_back = torch.isin(data["building"], data["building"].unique()[::10])
    train, check = (torch.nonzero(m).squeeze(1) for m in (~held_back, held_back))
    order = torch.Generator().manual_seed(seed)
    best, best_loss = None, float("inf")
    for _ in range(epochs):
        for index in train[torch.randperm(len(train), generator=order)].split(size):
            optimizer.zero_grad(set_to_none=True)
            loss_of(teacher, batch_of(data, index, cfg.device)).backward()
            nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            optimizer.step()
        now = mean_loss(teacher, data, check, cfg.device)
        if now < best_loss:
            best, best_loss = copy.deepcopy(teacher.state_dict()), now
    teacher.load_state_dict(best)
    return teacher


@torch.no_grad()
def plain_error(teacher, name, data, index, device) -> float:
    """The same result in units a person can picture. See UNITS."""
    outputs = []
    for c in index.split(256):
        b = batch_of(data, c, device)
        outputs.append(teacher.read((b["rgb"], b["goal"]), None).float().cpu())
    out, target = torch.cat(outputs), data[name][index]
    if name == "depth":
        guess = out.view(-1, len(DEPTH_EDGES) + 1).argmax(1)
        ok = target.flatten() >= 0
        return 100 * (guess == target.flatten())[ok].float().mean().item()
    if name == "reach":  # the mean of both classes, so that always saying "floor" scores 50
        right = (out > 0) == (target.flatten(1) > 0.5)
        return 50 * sum(right[target.flatten(1) == c].float().mean().item() for c in (0, 1))
    if name == "pose":
        return (out[:, [0, 2]] - target[:, [0, 2]]).norm(dim=1).median().item()
    return (out.squeeze(1) - target).abs().mean().item()


UNITS = {"depth": "% of cells right", "reach": "% right, both classes equal",
         "pose": "m median error", "path": "m mean error"}  # fmt: skip


def explained(losses, draws=2000, seed=0):
    """Share of the guess's error explained, with 95% intervals from resampling buildings."""
    arrays = {k: np.asarray(v) for k, v in losses.items()}
    n = len(arrays["guess"])
    picks = np.random.default_rng(seed).integers(n, size=(draws, n))
    share = lambda k, i: 100 * (1 - arrays[k][i].mean(-1) / arrays["guess"][i].mean(-1))
    out = {}
    for k in ("read", "learn"):
        out[k] = [float(share(k, np.arange(n))), *_ends(share(k, picks))]
    gap = lambda i: share("learn", i) - share("read", i)
    out["gap"] = [float(gap(np.arange(n))), *_ends(gap(picks))]
    return out


def _ends(values):
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def groups(name, data, threshold):
    """The rows each result is about. Position needs the goal in view. Distance is split by it."""
    seen = data["pose"][:, 5] > threshold
    if name == "pose":
        return {", goal in view": seen}
    if name == "path":
        return {", goal in view": seen, ", goal out of view": ~seen}
    return {"": torch.ones_like(seen)}


def run(cfg, backbone, train, val, seeds, epochs, size) -> list:
    rows = []
    for name, title in TARGETS.items():
        fitted = {
            reader: [fit(cfg, backbone, name, reader, train, s, epochs, size) for s in range(seeds)]
            for reader in READERS
        }
        for suffix, mask in groups(name, val, cfg.visibility_threshold).items():
            by_building = [
                torch.nonzero(mask & (val["building"] == b)).squeeze(1)
                for b in val["building"].unique()
            ]
            by_building = [i for i in by_building if len(i)]
            if not by_building:
                continue
            losses = {
                reader: np.mean(
                    [[mean_loss(t, val, i, cfg.device) for i in by_building] for t in teachers], 0
                )
                for reader, teachers in fitted.items()
            }
            index = torch.cat(by_building)
            units = {
                reader: float(
                    np.mean([plain_error(t, name, val, index, cfg.device) for t in teachers])
                )
                for reader, teachers in fitted.items()
            }
            row = dict(target=title + suffix, buildings=len(by_building), pairs=len(index),
                       explained=explained(losses), units=units, unit=UNITS[name])  # fmt: skip
            rows.append(row)
            print(line(row), flush=True)
    return rows


def line(row) -> str:
    cell = lambda k: "{:.0f}% [{:.0f}, {:.0f}]".format(*row["explained"][k])
    units = " / ".join(f"{row['units'][k]:.2f}" for k in READERS)
    return (f"| {row['target']} | {row['buildings']} | {cell('read')} | {cell('learn')} | "
            f"{cell('gap')} | {units} {row['unit']} |")  # fmt: skip


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--train", required=True, help="scene list for fitting the readouts")
    p.add_argument("--val", required=True, help="scene list for the result")
    p.add_argument("--out", required=True)
    p.add_argument("--train-pairs", type=int, default=12000)
    p.add_argument("--val-pairs", type=int, default=3000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--set", nargs="*", default=[], help="e.g. dune_weights=... device=cpu gpu=-1")
    a = p.parse_args(argv)
    train_scenes, val_scenes = read_scenes(a.train), read_scenes(a.val)
    if set(map(os.path.basename, train_scenes)) & set(map(os.path.basename, val_scenes)):
        raise ValueError("a building is in both lists")
    if len(train_scenes) < 2:
        raise ValueError("at least two training buildings are needed")
    settings = {"image_size": 224, **parse_overrides(a.set)}
    cfg = Config(teacher="probe", network="dune", **settings)
    encoder = DuneEncoder(cfg)
    backbone = encoder._backbone[0]
    train = collect(cfg, train_scenes, a.train_pairs, a.workers, 1, encoder.look)
    val = collect(cfg, val_scenes, a.val_pairs, a.workers, 2, encoder.look)
    print(f"{len(train['rgb'])} pairs from {len(train_scenes)} training buildings, "
          f"{len(val['rgb'])} from {len(val_scenes)} unseen ones\n")  # fmt: skip
    print("| Target | Buildings | DUNE already explains | Learnable from DUNE | Gap | "
          "Guess / DUNE / learned |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    rows = run(cfg, backbone, train, val, a.seeds, a.epochs, a.batch)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(settings=vars(a), dune_weights=cfg.dune_weights, results=rows), f, indent=1)
