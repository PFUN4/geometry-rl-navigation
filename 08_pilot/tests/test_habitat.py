"""Real habitat-sim on small generated rooms, rendered on the CPU."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("habitat_sim")

from geonav import evaluate, report  # noqa: E402
from geonav.env import FORWARD, LEFT, RIGHT, STOP, Episode, ImageNavEnv  # noqa: E402
from geonav.vec import VecEnv  # noqa: E402


@pytest.fixture(scope="module")
def env(rooms):
    from geonav.config import make_config

    e = ImageNavEnv(make_config("B", gpu=-1, device="cpu"), rooms[:1], seed=0)
    yield e
    e.close()


def episode(env, start, start_yaw, goal, goal_yaw):
    env.load_scene(env.scenes[0])
    snap = env.sim.pathfinder.snap_point
    start, goal = snap(np.float32(start)), snap(np.float32(goal))
    return Episode(env.scenes[0], list(start), start_yaw, list(goal), goal_yaw,
                   env.geodesic(start, goal))  # fmt: skip


def test_scripted_success_reward_and_spl(env):
    # Open floor: goal 2 m straight ahead, looking the same way.
    env.reset(episode(env, [-2, 0, 3], 0.0, [-2, 0, 1], 0.0))
    assert abs(env.distance - 2.0) < 0.05
    total = 0.0
    for _ in range(4):
        _, r, done, _ = env.step(FORWARD)
        assert not done and abs(r - (0.25 - 0.01)) < 0.02
        total += r
    env.distance = min(env.distance, 1.0)  # rounding at exactly 1 m
    _, r, done, info = env.step(STOP)
    assert done and info["success"] == 1 and abs(r - 9.99) < 1e-6
    assert info["spl"] == 1.0 and info["steps"] == 5 and abs(info["path_length"] - 1.0) < 0.01
    assert abs(info["episode_return"] - total - r) < 1e-6


def test_detour_lowers_spl(env):
    env.reset(episode(env, [-2, 0, 3], math.pi, [-2, 0, 1], 0.0))
    for a in [FORWARD] * 2 + [LEFT] * 18 + [FORWARD] * 8:
        env.step(a)
    _, _, _, info = env.step(STOP)
    assert info["success"] == 1
    assert abs(info["spl"] - 2.0 / 2.5) < 0.04


def test_early_stop_fails_and_time_limit_ends_the_episode(env):
    ep = episode(env, [-2, 0, 3], 0.0, [-2, 0, 1], 0.0)
    env.reset(ep)
    _, r, done, info = env.step(STOP)
    assert done and info["success"] == 0 and info["spl"] == 0 and r < 0
    env.reset(ep)
    env.steps = env.cfg.max_episode_steps - 1
    _, _, done, info = env.step(LEFT)
    assert done and info["success"] == 0


def test_no_sliding_along_walls(env):
    # Facing the outer wall at an angle. With sliding the agent would keep moving along it.
    env.reset(episode(env, [-3.7, 0, 3], math.radians(60), [-2, 0, 1], 0.0))
    for _ in range(4):
        env.step(FORWARD)
    before = env.position.copy()
    for _ in range(4):
        env.step(FORWARD)
    assert np.linalg.norm(env.position - before) < 0.02 and env.collisions >= 4


def test_turning_directions_and_pose_label(env):
    env.reset(episode(env, [-2, 0, 3], 0.0, [-2, 0, 1], 0.0))
    env.step(LEFT)
    pose = env.labels()["pose"]
    # After a left turn the goal lies to the right (+x) and is turned right relative to us.
    assert pose[0] > 0.3 and pose[2] < -1.9
    assert abs(math.degrees(math.atan2(pose[4], pose[3])) + 10) < 0.1
    env.step(RIGHT)
    env.step(RIGHT)
    assert abs(env.labels()["pose"][0] + pose[0]) < 0.02


def test_visibility_label_at_the_goal_and_facing_away(env):
    obs = env.reset(episode(env, [-2, 0, 1], 0.3, [-2, 0, 1], 0.3))
    assert env.labels()["pose"][5] > 0.95
    assert np.abs(obs["rgb"].astype(int) - obs["goal"]).mean() < 2
    obs = env.reset(episode(env, [-2, 0, 1], 0.3 + math.pi, [-2, 0, 1], 0.3))
    assert env.labels()["pose"][5] < 0.05
    # Behind the inner wall at x = 0, facing the goal position: the wall hides everything.
    obs = env.reset(episode(env, [1, 0, -3], math.pi / 2, [-2, 0, -3], math.pi / 2))
    assert env.labels()["pose"][5] < 0.05


def test_depth_label_in_front_of_a_wall(rooms):
    from geonav.config import make_config

    e = ImageNavEnv(make_config("C", gpu=-1, device="cpu"), rooms[:1], seed=0)
    # The outer wall's inner face is at x = -3.95. Looking along -x from x = -2.5 it is 1.45 m away.
    e.load_scene(rooms[0])
    y = e.sim.pathfinder.snap_point(np.float32([-2.5, 0, 0]))[1]
    ep = Episode(rooms[0], [-2.5, y, 0], math.pi / 2, [-2.5, y, 2], 0.0, 2.0)
    e.reset(ep)
    label = e.labels()["depth"]
    assert (label == 1).all(), label
    e.close()


def test_path_label_goes_around_the_wall(rooms):
    from geonav.config import make_config

    e = ImageNavEnv(make_config("H", gpu=-1, device="cpu"), rooms[:1], seed=0)
    e.load_scene(rooms[0])
    snap = e.sim.pathfinder.snap_point
    start, goal = snap(np.float32([-1, 0, -3])), snap(np.float32([1, 0, -3]))
    e.reset(Episode(rooms[0], list(start), 0.0, list(goal), 0.0, e.geodesic(start, goal)))
    # 2 m apart, but the wall between them ends at z = 0, so the walk is over 6 m.
    before = e.labels()["path"]
    assert 6.0 < before < 7.0
    for _ in range(18):
        e.step(LEFT)
    assert abs(e.labels()["path"] - before) < 1e-3  # turning does not change it
    e.step(FORWARD)
    after = e.labels()["path"]
    assert 0.15 < before - after <= 0.26
    e.close()


def test_reach_label_stops_at_walls_and_sees_past_them(rooms):
    from geonav.config import make_config

    e = ImageNavEnv(make_config("N", gpu=-1, device="cpu"), rooms[:1], seed=0)
    e.load_scene(rooms[0])

    def reach(x, z, yaw, walk):
        e.cfg.reach_walk = walk
        start = e.sim.pathfinder.snap_point(np.float32([x, 0, z]))
        e.reset(Episode(rooms[0], list(start), yaw, [-2, start[1], 1], 0.0, 2.0))
        return e.labels()["reach"]

    # Looking along -x at the outer wall, whose inner face is 1.45 m away: rows 0 to 2 are floor.
    np.testing.assert_array_equal(reach(-2.5, 1, math.pi / 2, 6.0).min(1), [1, 1, 1, 0, 0, 0, 0, 0])
    # Looking along +x at the inner wall at x = 0, which ends at z = 0. The floor behind it is
    # not in view. It counts only when the walk around the wall is allowed.
    near, far = (reach(-1, -3, -math.pi / 2, walk) for walk in (4.0, 9.0))
    # Columns 0 and 1 lie outside the building.
    assert near[0, 2:].all() and not near[3:, 2:7].any() and not near[:, :2].any()
    assert far[3:, 2:7].all() and not far[:, :2].any()
    e.close()


def test_stop_and_heading_errors(env):
    env.reset(episode(env, [-2, 0, 1.5], math.radians(-170), [-2, 0, 1], math.radians(170)))
    info = env.step(STOP)[3]
    assert abs(info["stop_error"] - 0.5) < 0.01 and abs(info["heading_error"] - 20) < 0.1


def test_random_episodes_respect_distance_and_scene_rotation(rooms, small):
    e = ImageNavEnv(small("A", episodes_per_scene=2), rooms, seed=1)
    e.max_distance = 3.0
    seen = []
    for _ in range(6):
        obs = e.reset()
        assert set(obs) == {"rgb", "goal"} and e.labels() == {} and obs["rgb"].shape == (112, 112, 3)
        assert 1.0 <= e.episode.distance <= 3.0
        seen.append(e.scene)
    e.close()
    assert set(seen) == set(rooms) and seen[0] == seen[1]


def test_worker_errors_reach_the_main_process(small):
    import functools

    v = VecEnv([functools.partial(ImageNavEnv, small("A"), ["/nonexistent.glb"], 0)])
    with pytest.raises(RuntimeError, match="environment 0"):
        v.reset()
    v.close()


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_all(commands, parallel=4):
    """Run `python -m geonav ...` commands, a few at a time, and return their output."""
    outputs = []
    for i in range(0, len(commands), parallel):
        group = [
            subprocess.Popen([sys.executable, "-m", "geonav", *c], cwd=ROOT, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for c in commands[i : i + parallel]
        ]  # fmt: skip
        for p in group:
            out = p.communicate(timeout=100)[0]
            assert p.returncode == 0, out[-3000:]
            outputs.append(out)
    return outputs


@pytest.fixture(scope="module")
def finished_runs(rooms, tmp_path_factory):
    """Every arm trained for two updates from the command line, three of them with two seeds."""
    folder = tmp_path_factory.mktemp("runs")
    scenes = folder / "train.txt"
    scenes.write_text("\n".join(rooms[:2]))
    small = ("device=cpu gpu=-1 num_envs=1 minibatches=1 rollout=16 aux_frames=4 "
             "base_channels=16 max_episode_steps=30 vggt_weights=random-debug save_every=16 "
             "dune_weights=random-debug fusion_dim=48 total_steps=32").split()  # fmt: skip
    commands = {
        f"{arm}_{seed}": ["train", "--arm", arm, "--seed", str(seed), "--scenes", str(scenes),
                          "--out", str(folder / f"{arm}_{seed}"), *small]
        for seed, arms in enumerate(["ACDFR", "ARF"]) for arm in arms
    }  # fmt: skip
    # One arm with the DUNE network. It is evaluated, but reports refuse to mix networks.
    commands["dune_R_0"] = ["train", "--arm", "R", "--seed", "0", "--scenes", str(scenes),
                            "--out", str(folder / "dune_R_0"), *small, "network=dune"]  # fmt: skip
    run_all(list(commands.values()))
    return folder, commands


def test_every_arm_trains_evaluates_and_reports(finished_runs, rooms, capsys):
    folder, _ = finished_runs
    val = folder / "val.txt"
    val.write_text(rooms[2])
    episodes = str(folder / "episodes.json")
    run_all([["episodes", "--scenes", str(val), "--out", episodes, "--per-bin", "2",
              "--gpu", "-1"]])  # fmt: skip
    listed = json.load(open(episodes))
    assert [e["difficulty"] for e in listed] == ["easy"] * 2 + ["medium"] * 2 + ["hard"] * 2
    for e in listed:
        low, high = evaluate.BINS[e["difficulty"]]
        assert low <= e["distance"] <= high

    policies = sorted(str(p) for p in folder.glob("*/policy_32.pt"))
    assert len(policies) == 9
    run_all([["evaluate", "--episodes", episodes, "--policy", *policies, "--num-envs", "3",
              "--device", "cpu", "--gpu", "-1"]])  # fmt: skip
    results = [str(p) for p in folder.glob("*/eval_32.json")]
    with pytest.raises(ValueError, match="differ in network"):
        report.main(results)
    report.main([p for p in results if "dune" not in p])
    out = capsys.readouterr().out
    assert "| F (route) | 2 |" in out and "| R minus F (route) | 2 |" in out
    assert "| R minus C | 1 |" in out and "| C minus R" not in out

    # Same result with a different number of workers.
    saved = torch.load(policies[0], weights_only=True)
    eps = [Episode(**e) for e in listed]
    cfg = evaluate.policy_config(saved["config"])
    envs = evaluate.make_workers(cfg, eps, 1)
    one = evaluate.evaluate(saved, cfg, eps, envs)
    three = json.load(open(policies[0].replace("policy", "eval").replace(".pt", ".json")))
    assert one == three["results"]
    assert [r["episode"] for r in one] == list(range(6))

    # Training scenes are refused.
    with pytest.raises(ValueError, match="used in training"):
        evaluate.evaluate(saved, cfg, [eps[0]._replace(scene=rooms[0])], envs)
    envs.close()


def test_run_resumes_from_the_command_line(finished_runs):
    folder, commands = finished_runs
    command, run = commands["F_1"], folder / "F_1"
    assert "already finished" in run_all([command])[0]
    state = torch.load(run / "last.pt", weights_only=True)
    state["steps"], state["updates"] = 16, 1  # pretend the job was killed half way
    torch.save(state, run / "last.pt")
    assert "resumed" in run_all([command])[0]
    steps = [json.loads(line)["steps"] for line in open(run / "log.jsonl")]
    assert steps == [16, 32, 32]
