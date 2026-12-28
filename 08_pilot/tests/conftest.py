import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geonav.config import make_config  # noqa: E402

SMALL = dict(
    device="cpu", gpu=-1, num_envs=2, rollout=8, aux_frames=4, minibatches=2, base_channels=16,
    vggt_weights="random-debug", amp=False,
)  # fmt: skip


@pytest.fixture
def small():
    """Small config for an arm."""
    return lambda arm="A", **k: make_config(arm, k.pop("control_teacher", None), **{**SMALL, **k})


def build_room(path, seed):
    """8 x 8 m room with two inner walls, coloured by `seed`, as a .glb file."""
    trimesh = pytest.importorskip("trimesh")
    from trimesh.visual.material import PBRMaterial

    rng = np.random.default_rng(seed)
    scene = trimesh.Scene()

    def box(size, centre):
        m = trimesh.creation.box(extents=size)
        m.apply_translation(centre)
        colour = [*rng.uniform(0.2, 1, 3), 1.0]
        m.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(baseColorFactor=colour))
        scene.add_geometry(m)

    w, h = 8.0, 2.6
    box([w, 0.1, w], [0, -0.05, 0])
    for x, z, dx, dz in [(-w / 2, 0, 0.1, w), (w / 2, 0, 0.1, w), (0, -w / 2, w, 0.1),
                         (0, w / 2, w, 0.1), (0, -2, 0.1, 4), (2, 1.5, 4, 0.1)]:  # fmt: skip
        box([dx, h, dz], [x, h / 2, z])
    # habitat-sim expects scans with z up, as in Gibson and HM3D, and turns them itself.
    scene.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    scene.export(str(path))
    return str(path)


@pytest.fixture(scope="session")
def rooms(tmp_path_factory):
    pytest.importorskip("habitat_sim")
    folder = tmp_path_factory.mktemp("rooms")
    return [build_room(folder / f"room{i}.glb", i) for i in range(3)]


class CueEnv:
    """No simulator: the goal image's colour says which of the four actions pays 1."""

    def __init__(self, seed, size=112, length=8):
        self.rng = np.random.default_rng(seed)
        self.size, self.length = size, length
        self.max_distance = 0.0

    def _obs(self):
        rgb = np.full((self.size, self.size, 3), 128, np.uint8)
        goal = np.zeros_like(rgb)
        goal[..., :] = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)][self.answer]
        labels = {
            "depth": np.full((4, 4), 3, np.int64),
            "pose": np.zeros(6, np.float32),
            "path": np.float32(4.0),
        }
        return {"rgb": rgb, "goal": goal, "labels": labels}

    def reset(self):
        self.t, self.total = 0, 0.0
        self.answer = int(self.rng.integers(4))
        return self._obs()

    def step(self, action):
        reward = float(action == self.answer)
        self.t, self.total = self.t + 1, self.total + reward
        done = self.t == self.length
        info = {}
        if done:
            info = dict(success=self.total / self.length, spl=0.0, steps=self.t,
                        final_distance=0.0, episode_return=self.total)  # fmt: skip
        self.answer = int(self.rng.integers(4))
        return self._obs(), reward, done, info

    def close(self):
        pass


@pytest.fixture
def cue_envs():
    from geonav.vec import SerialVecEnv

    return lambda cfg, offset=0: SerialVecEnv(
        [lambda i=i: CueEnv(offset + cfg.seed * 1000 + i, cfg.image_size) for i in range(cfg.num_envs)]
    )
