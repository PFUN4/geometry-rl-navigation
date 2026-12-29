"""The probe must find knowledge where it is, and only there."""
import json
import os
import subprocess
import sys

import pytest
import torch

from geonav.config import Config
from geonav.model import DuneEncoder
from geonav.probe import Linear, explained, fit, plain_error, run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def made_up(buildings, each, seed):
    """Reachable floor is written plainly in the view's features. Walking distance is not: it
    depends on whether the view and the goal agree, which no linear readout can tell."""
    g = torch.Generator().manual_seed(seed)
    n = buildings * each
    view, goal = (torch.randn(n, 4, 64, generator=g) for _ in range(2))
    a, b = (torch.randint(0, 2, (n,), generator=g) * 2.0 - 1 for _ in range(2))
    view[..., 0], goal[..., 0] = 3 * a[:, None], 3 * b[:, None]
    floor = (view[:, 0, 1:2] > 0).float()
    view[:, :, 1] = view[:, :1, 1]
    return dict(rgb=view, goal=goal, path=5 + 2 * a * b, reach=floor[:, :, None].expand(n, 8, 8),
                building=torch.arange(n) // each)  # fmt: skip


@pytest.fixture
def setup():
    cfg = Config(teacher="probe", network="dune", image_size=28, dune_weights="random-debug",
                 device="cpu", fusion_dim=48, hidden_dim=16)  # fmt: skip
    return cfg, DuneEncoder(cfg)._backbone[0]


def test_probe_tells_open_knowledge_from_learnable_knowledge(setup):
    cfg, backbone = setup
    train, val = made_up(20, 60, 0), made_up(10, 60, 1)
    index = torch.arange(len(val["path"]))
    loss = lambda name, reader: plain_error(
        fit(cfg, backbone, name, reader, train, 0, 12, 64), name, val, index, "cpu"
    )
    floor = {r: loss("reach", r) for r in ("guess", "read")}
    assert floor["guess"] == 50 and floor["read"] > 85, floor
    walk = {r: loss("path", r) for r in ("guess", "read", "learn")}
    assert walk["guess"] > 1.8 and walk["read"] > 1.7 and walk["learn"] < 0.8, walk


def test_linear_readout_is_linear():
    torch.manual_seed(0)
    net = Linear(8, 4, 5)
    x, y = ((torch.randn(3, 16, 8), torch.randn(3, 16, 8)) for _ in range(2))
    zero = net((torch.zeros(3, 16, 8),) * 2, None)
    total = net((x[0] + y[0], x[1] + y[1]), None)
    torch.testing.assert_close(total + zero, net(x, None) + net(y, None), atol=1e-5, rtol=1e-4)


def test_explained_uses_buildings_as_the_unit():
    out = explained({"guess": [2.0, 4.0], "read": [1.0, 2.0], "learn": [0.0, 0.0]})
    assert out["read"] == [50, 50, 50] and out["learn"] == [100, 100, 100]
    assert out["gap"] == [50, 50, 50]


def test_probe_runs_from_the_command_line(rooms, tmp_path):
    for name, scenes in [("train", rooms[:2]), ("val", rooms[2:])]:
        (tmp_path / name).write_text("\n".join(scenes))
    out = tmp_path / "probe.json"
    command = [sys.executable, "-m", "geonav", "probe", "--train", str(tmp_path / "train"),
               "--val", str(tmp_path / "val"), "--out", str(out), "--train-pairs", "16",
               "--val-pairs", "12", "--workers", "2", "--seeds", "1", "--epochs", "1", "--set",
               "dune_weights=random-debug", "device=cpu", "gpu=-1", "fusion_dim=48",
               "image_size=112"]  # fmt: skip
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stderr[-3000:]
    rows = json.load(open(out))["results"]
    names = [r["target"] for r in rows]
    assert names[0] == "Depth" and "Reachable floor" in names
    # Every second pair faces the goal, so both kinds of pair must be there.
    assert {"Walking distance, goal in view", "Walking distance, goal out of view"} <= set(names)
