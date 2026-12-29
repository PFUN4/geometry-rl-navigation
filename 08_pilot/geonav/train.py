"""Train one arm with one seed. Run the same command again to resume.

python -m geonav train --arm C --seed 0 --scenes scenes/train.txt --out runs/C_0
"""
import argparse
import functools
import json
import os

import torch

from .config import ARMS, Config, make_config, parse_overrides
from .env import ImageNavEnv
from .ppo import Trainer
from .teachers import TEACHERS
from .vec import VecEnv


def read_scenes(path):
    with open(path) as f:
        scenes = [line.strip() for line in f if line.strip()]
    missing = [s for s in scenes if not os.path.isfile(s)]
    if missing or not scenes:
        raise FileNotFoundError(f"{path}: {len(missing)} scene files missing, e.g. {missing[:3]}")
    return scenes


def make_vec(cfg: Config, restart: int = 0) -> VecEnv:
    """Split the scenes over the workers. With more workers than scenes, scenes are shared."""
    n = cfg.num_envs
    makers = []
    for i in range(n):
        mine = cfg.scenes[i::n] or [cfg.scenes[i % len(cfg.scenes)]]
        seed = cfg.seed * 1_000_003 + restart * 10_007 + i
        makers.append(functools.partial(ImageNavEnv, cfg, mine, seed))
    return VecEnv(makers)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--scenes", required=True, help="text file with one .glb path per line")
    p.add_argument("--out", required=True)
    p.add_argument("--control-teacher", choices=sorted(TEACHERS),
                   help="arm F only: which teacher to shuffle (default route)")  # fmt: skip
    p.add_argument("overrides", nargs="*", help="settings from geonav/config.py, e.g. num_envs=16")
    a = p.parse_args(argv)

    cfg = make_config(
        a.arm, a.control_teacher, seed=a.seed, scenes=read_scenes(a.scenes), out=a.out,
        **parse_overrides(a.overrides),
    )  # fmt: skip
    if cfg.device == "cuda":
        torch.backends.cudnn.benchmark = True
    os.makedirs(cfg.out, exist_ok=True)
    checkpoint = os.path.join(cfg.out, "last.pt")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True) if os.path.exists(
        checkpoint) else None  # fmt: skip
    if state is not None and state["steps"] >= cfg.total_steps:
        print(f"{cfg.out} is already finished")
        return
    if state is None:
        with open(os.path.join(cfg.out, "config.json"), "w") as f:
            json.dump(vars(cfg), f, indent=1)

    envs = make_vec(cfg, restart=0 if state is None else state["updates"])
    try:
        trainer = Trainer(cfg, envs)
        if state is not None:
            trainer.load(state)
            print(f"resumed {cfg.out} at step {trainer.steps}")
        trainer.train()
    finally:
        envs.close()
