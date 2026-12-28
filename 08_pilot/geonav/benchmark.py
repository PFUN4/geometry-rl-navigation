"""Measure training speed of each arm on this machine and project the cost of the pilot.

python -m geonav benchmark --scenes scenes/train.txt
"""
import argparse
import time

import torch

from .config import ARMS, make_config, parse_overrides
from .ppo import Trainer
from .train import make_vec, read_scenes


def measure(cfg, updates):
    envs = make_vec(cfg)
    try:
        trainer = Trainer(cfg, envs)
        trainer.begin()
        trainer.update(trainer.collect())  # warm up
        trainer.timer.clear()
        if cfg.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(updates):
            trainer.update(trainer.collect())
        seconds = time.perf_counter() - start
    finally:
        envs.close()
    memory = torch.cuda.max_memory_allocated() / 1e9 if cfg.device == "cuda" else float("nan")
    parts = {k: v / seconds for k, v in trainer.timer.items()}
    return updates * cfg.num_envs * cfg.rollout / seconds, memory, parts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--scenes", required=True)
    p.add_argument("--arms", nargs="+", default=list("ABCDFH"), choices=sorted(ARMS))
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--pilot-seeds", type=int, default=3)
    p.add_argument("--set", nargs="*", default=[], help="e.g. num_envs=16 vggt_image_size=168")
    a = p.parse_args(argv)
    scenes, days = read_scenes(a.scenes), 0.0
    print("| Arm | Steps/s | Torch GPU memory (GB) | Time spent |")
    print("|---|---|---|---|")
    for arm in a.arms:
        cfg = make_config(arm, scenes=scenes, **parse_overrides(a.set))
        speed, memory, parts = measure(cfg, a.updates)
        days += a.pilot_seeds * cfg.total_steps / speed / 86400
        split = ", ".join(f"{k} {v:.0%}" for k, v in sorted(parts.items(), key=lambda x: -x[1]))
        print(f"| {arm} | {speed:.0f} | {memory:.1f} | {split} |", flush=True)
    print(f"\n{len(a.arms)} arms x {a.pilot_seeds} seeds x {cfg.total_steps:,} steps, one run at a "
          f"time: {days:.1f} GPU-days")  # fmt: skip
