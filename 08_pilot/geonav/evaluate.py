"""Evaluate on held-out scenes with a fixed list of episodes shared by every arm and seed.

python -m geonav episodes --scenes scenes/val.txt --out scenes/val_episodes.json
python -m geonav evaluate --episodes scenes/val_episodes.json --policy runs/C_0/policy_*.pt
"""
import argparse
import functools
import json
import os
import re

import numpy as np
import torch

from .config import Config
from .env import Episode, ImageNavEnv, SceneTooSmall
from .model import Policy
from .train import read_scenes
from .vec import VecEnv, stack

BINS = {"easy": (1.5, 3.0), "medium": (3.0, 5.0), "hard": (5.0, 10.0)}


def make_episodes(scenes, per_bin, seed, gpu) -> list:
    env = ImageNavEnv(Config(gpu=gpu), scenes, seed)
    episodes = []
    try:
        for scene in scenes:
            env.load_scene(scene)
            for name, (low, high) in BINS.items():
                try:
                    episodes += [env.sample_episode(low, high, name) for _ in range(per_bin)]
                except SceneTooSmall as e:
                    print(f"skipped: {e} ({name})")
    finally:
        env.close()
    return episodes


def scene_name(path: str) -> str:
    return os.path.basename(path).split(".")[0]


def policy_config(saved: dict, **changes) -> Config:
    """The training settings without the teacher, so evaluation renders RGB only."""
    neutral = dict(arm="eval", teacher="none", shuffle_targets=False, seed=0, out="")
    return Config(**{**saved, **neutral, **changes})


def make_workers(cfg: Config, episodes, num_envs) -> VecEnv:
    n = min(num_envs, len(episodes))
    scenes = [episodes[0].scene]
    return VecEnv([functools.partial(ImageNavEnv, cfg, scenes, i) for i in range(n)])


@torch.no_grad()
def evaluate(checkpoint, cfg, episodes, envs, seed=0, greedy=False) -> list:
    """cfg comes from policy_config and envs from make_workers."""
    saved = checkpoint["config"]
    overlap = {scene_name(e.scene) for e in episodes} & {scene_name(s) for s in saved["scenes"]}
    if overlap:
        raise ValueError(f"evaluation scenes were used in training: {sorted(overlap)}")
    device, n = cfg.device, len(envs)
    policy = Policy(cfg).to(device).eval()
    policy.load_state_dict(checkpoint["policy"])

    # Contiguous blocks, so each worker loads few scenes.
    order = sorted(range(len(episodes)), key=lambda i: episodes[i].scene)
    queues = [list(q) for q in np.array_split(order, n)]

    current, rngs, observations = [None] * n, [None] * n, [None] * n
    hidden = policy.initial_state(n, device)
    previous = torch.zeros(n, dtype=torch.long, device=device)
    start = torch.ones(n, dtype=torch.bool, device=device)
    results = [None] * len(episodes)

    def begin(workers):
        workers = [i for i in workers if queues[i]]
        for i in workers:
            current[i] = int(queues[i].pop(0))
            # One random stream per episode: results do not depend on the number of workers.
            rngs[i] = np.random.default_rng([seed, current[i]])
            envs.send(i, "reset", (episodes[current[i]],))
        for i in workers:
            observations[i] = envs.receive(i)
            previous[i], start[i] = 0, True

    begin(range(n))
    while any(c is not None for c in current):
        obs = stack(observations)
        view = policy.look(torch.from_numpy(obs["rgb"]).to(device))[None]
        goal = policy.look(torch.from_numpy(obs["goal"]).to(device))[None]
        logits, _, hidden, *_ = policy(view, goal, previous[None], start[None], hidden)
        start[:] = False
        logp = logits[0].log_softmax(-1).cpu().numpy()
        active = [i for i in range(n) if current[i] is not None]
        for i in active:
            noise = 0.0 if greedy else rngs[i].gumbel(size=logp.shape[1])
            action = int(np.argmax(logp[i] + noise))
            previous[i] = action + 1
            envs.send(i, "step_once", (action,))
        finished = []
        for i in active:
            observations[i], _, done, info = envs.receive(i)
            if done:
                results[current[i]] = dict(info, episode=current[i])
                current[i] = None
                finished.append(i)
        begin(finished)
    return results


def summary(results) -> dict:
    mean = lambda rows: {k: float(np.mean([r[k] for r in rows])) for k in ("success", "spl")}
    out = {"all": mean(results)}
    for name in BINS:
        rows = [r for r in results if r["difficulty"] == name]
        if rows:
            out[name] = mean(rows)
    arrived = [r for r in results if r["success"]]
    if arrived:  # how precisely the successful episodes ended
        for k in ("stop_error", "heading_error"):
            out["all"][k] = float(np.mean([r[k] for r in arrived]))
    return out


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0, help="-1 renders on the CPU")
    return p


def main_episodes(argv=None):
    p = parser()
    p.add_argument("--scenes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-bin", type=int, default=100, help="episodes per scene and difficulty")
    a = p.parse_args(argv)
    episodes = make_episodes(read_scenes(a.scenes), a.per_bin, a.seed, a.gpu)
    with open(a.out, "w") as f:
        json.dump([e._asdict() for e in episodes], f)
    print(f"wrote {len(episodes)} episodes to {a.out}")


def main(argv=None):
    p = parser()
    p.add_argument("--episodes", required=True)
    p.add_argument("--policy", required=True, nargs="+")
    p.add_argument("--num-envs", type=int, default=14)
    p.add_argument("--device", default="cuda")
    p.add_argument("--greedy", action="store_true", help="most likely action instead of sampling")
    a = p.parse_args(argv)
    with open(a.episodes) as f:
        episodes = [Episode(**ep) for ep in json.load(f)]
    envs, env_cfg = None, None
    try:
        for path in a.policy:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            saved = checkpoint["config"]
            cfg = policy_config(saved, device=a.device, gpu=a.gpu)
            if cfg != env_cfg:  # keep the simulators when the task is the same
                if envs is not None:
                    envs.close()
                envs, env_cfg = make_workers(cfg, episodes, a.num_envs), cfg
            rows = evaluate(checkpoint, cfg, episodes, envs, a.seed, a.greedy)
            out = dict(
                arm=saved["arm"], teacher=saved["teacher"], seed=saved["seed"],
                network=saved["network"], steps=checkpoint["steps"], greedy=a.greedy,
                episodes_file=os.path.abspath(a.episodes), summary=summary(rows), results=rows,
            )  # fmt: skip
            target = re.sub(r"policy_(\d+)\.pt$", r"eval_\1.json", path)
            if target == path:
                target = path + ".eval.json"
            with open(target, "w") as f:
                json.dump(out, f)
            print(target, json.dumps(out["summary"]), flush=True)
    finally:
        if envs is not None:
            envs.close()
