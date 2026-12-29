"""Pairs of a view and a goal photo with every label, for probe.py.

Apart from probe.py so that simulator workers do not load torch.
"""
import math

import numpy as np

from .env import ImageNavEnv, SceneTooSmall


class ProbeEnv(ImageNavEnv):
    def draw(self, scene: str, n: int, seed: int) -> dict:
        """n pairs from one building. In every second pair the agent faces the goal.

        Random pairs alone would rarely show the goal, so its position could not be tested.
        """
        self.load_scene(scene)
        self.sim.pathfinder.seed(seed)
        self.rng = np.random.default_rng(seed)
        rows = []
        for i in range(n):
            try:
                episode = self.sample_episode(1.0, 10.0 if i % 2 else 5.0)
            except SceneTooSmall:
                continue
            if i % 2 == 0:
                right, _, back = np.subtract(episode.goal, episode.start)
                towards = math.atan2(-right, -back)
                yaws = towards + self.rng.uniform(-math.pi / 6, math.pi / 6, 2)
                episode = episode._replace(start_yaw=float(yaws[0]), goal_yaw=float(yaws[1]))
            obs = self.reset(episode)
            rows.append({**obs, **self.labels()})
        return {k: np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
