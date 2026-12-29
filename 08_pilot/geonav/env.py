"""Image-goal navigation in habitat-sim, without habitat-lab.

The policy only ever receives `rgb` and `goal`. `labels()` returns privileged information for the
teacher losses. It is a separate call, made only for the frames that a teacher supervises.
"""
import math
from typing import Dict, List, NamedTuple, Optional

import numpy as np

from .config import LABELS, Config
from .geometry import (
    patch_points,
    quantize_depth,
    reach_cells,
    relative_pose,
    visibility,
    yaw_rotation,
)

STOP, FORWARD, LEFT, RIGHT = range(4)
NUM_ACTIONS = 4
_SIM_ACTION = {FORWARD: "move_forward", LEFT: "turn_left", RIGHT: "turn_right"}


class Episode(NamedTuple):
    scene: str
    start: List[float]
    start_yaw: float
    goal: List[float]
    goal_yaw: float
    distance: float
    difficulty: str = ""


class SceneTooSmall(RuntimeError):
    """The scene has no start and goal pair in the requested distance range."""


class ImageNavEnv:
    def __init__(self, cfg: Config, scenes: List[str], seed: int):
        if not scenes:
            raise ValueError("no scenes given")
        self.cfg = cfg
        self.scenes = list(scenes)
        self.rng = np.random.default_rng(seed)
        self.wanted = LABELS[cfg.teacher]
        self.need_depth = bool({"depth", "pose"} & set(self.wanted))
        self.max_distance = cfg.max_start_distance
        self.sim = None
        self.scene: Optional[str] = None
        self._queue: List[str] = []
        self._episodes_in_scene = 0

    # ---------------------------------------------------------------- simulator

    def load_scene(self, scene: str) -> None:
        if scene == self.scene:
            return
        import habitat_sim

        cfg = self.cfg
        backend = habitat_sim.SimulatorConfiguration()
        backend.scene_id = scene
        backend.gpu_device_id = cfg.gpu
        backend.allow_sliding = cfg.allow_sliding
        backend.enable_physics = False
        backend.load_semantic_mesh = False
        backend.random_seed = int(self.rng.integers(2**31))

        sensors = []
        kinds = [("rgb", habitat_sim.SensorType.COLOR)]
        if self.need_depth:
            kinds.append(("depth", habitat_sim.SensorType.DEPTH))
        for name, kind in kinds:
            s = habitat_sim.CameraSensorSpec()
            s.uuid = name
            s.sensor_type = kind
            s.resolution = [cfg.image_size, cfg.image_size]
            s.position = np.array([0.0, cfg.camera_height, 0.0], dtype=np.float32)
            s.hfov = cfg.hfov
            sensors.append(s)

        spec, act = habitat_sim.agent.ActionSpec, habitat_sim.agent.ActuationSpec
        agent = habitat_sim.agent.AgentConfiguration()
        agent.height = cfg.agent_height
        agent.radius = cfg.agent_radius
        agent.sensor_specifications = sensors
        agent.action_space = {
            "move_forward": spec("move_forward", act(amount=cfg.forward_step)),
            "turn_left": spec("turn_left", act(amount=cfg.turn_angle)),
            "turn_right": spec("turn_right", act(amount=cfg.turn_angle)),
        }
        sim_cfg = habitat_sim.Configuration(backend, [agent])
        if self.sim is None:
            self.sim = habitat_sim.Simulator(sim_cfg)
        else:
            self.sim.reconfigure(sim_cfg)

        if not self.sim.pathfinder.is_loaded:
            nav = habitat_sim.NavMeshSettings()
            nav.set_defaults()
            nav.agent_radius = cfg.agent_radius
            nav.agent_height = cfg.agent_height
            if not self.sim.recompute_navmesh(self.sim.pathfinder, nav):
                raise RuntimeError(f"could not build a navigation mesh for {scene}")
        self.sim.pathfinder.seed(int(self.rng.integers(2**31)))
        self.scene = scene
        self._episodes_in_scene = 0

    def geodesic(self, a, b) -> float:
        import habitat_sim

        path = habitat_sim.ShortestPath()
        path.requested_start = np.asarray(a, dtype=np.float32)
        path.requested_end = np.asarray(b, dtype=np.float32)
        self.sim.pathfinder.find_path(path)
        return float(path.geodesic_distance)

    def sample_episode(self, low: float, high: float, difficulty: str = "") -> Episode:
        """Random start and goal in the loaded scene with low <= geodesic distance <= high."""
        finder = self.sim.pathfinder
        for _ in range(200):
            goal = finder.get_random_navigable_point()
            if not np.isfinite(goal).all() or finder.island_radius(goal) < 1.5:
                continue
            for _ in range(20):
                start = finder.get_random_navigable_point()
                d = self.geodesic(start, goal)
                if low <= d <= high:
                    yaws = self.rng.uniform(-math.pi, math.pi, 2)
                    return Episode(
                        self.scene,
                        [float(x) for x in start],
                        float(yaws[0]),
                        [float(x) for x in goal],
                        float(yaws[1]),
                        d,
                        difficulty,
                    )
        raise SceneTooSmall(f"{self.scene}: no episode between {low} and {high} m")

    def _place(self, position, yaw: float) -> Dict[str, np.ndarray]:
        import habitat_sim

        state = habitat_sim.AgentState()
        state.position = np.asarray(position, dtype=np.float32)
        state.rotation = habitat_sim.utils.quat_from_angle_axis(yaw, np.array([0.0, 1.0, 0.0]))
        self.sim.get_agent(0).set_state(state, reset_sensors=True)
        return self.sim.get_sensor_observations()

    def _pose(self):
        state = self.sim.get_agent(0).get_state()
        q = state.rotation
        return np.array(state.position, dtype=np.float64), 2.0 * math.atan2(q.y, q.w)

    # ---------------------------------------------------------------- episodes

    def _next_training_scene(self) -> str:
        if self.scene is not None and self._episodes_in_scene < self.cfg.episodes_per_scene:
            return self.scene
        if not self._queue:
            self._queue = [self.scenes[i] for i in self.rng.permutation(len(self.scenes))]
        self._episodes_in_scene = 0
        return self._queue.pop()

    def reset(self, episode: Optional[Episode] = None) -> dict:
        if episode is None:
            for _ in range(len(self.scenes) + 1):
                self.load_scene(self._next_training_scene())
                try:
                    episode = self.sample_episode(self.cfg.min_start_distance, self.max_distance)
                    break
                except SceneTooSmall:
                    self._episodes_in_scene = self.cfg.episodes_per_scene
            else:
                raise RuntimeError("no scene offers a training episode")
        else:
            self.load_scene(episode.scene)
        self._episodes_in_scene += 1
        self.episode = episode

        cfg = self.cfg
        view = self._place(episode.goal, episode.goal_yaw)
        self.goal_image = view["rgb"][..., :3].copy()
        if "pose" in self.wanted:
            points = patch_points(view["depth"], cfg.hfov, 16, cfg.max_depth)
            self.goal_points = points @ yaw_rotation(episode.goal_yaw).T + self._camera(
                np.asarray(episode.goal, dtype=np.float64)
            )

        view = self._place(episode.start, episode.start_yaw)
        self.position, _ = self._pose()
        self.distance = self.geodesic(self.position, episode.goal)
        self.path_length = 0.0
        self.steps = 0
        self.episode_return = 0.0
        self.collisions = 0
        return self._observation(view)

    def _camera(self, position: np.ndarray) -> np.ndarray:
        return position + np.array([0.0, self.cfg.camera_height, 0.0])

    def _observation(self, view) -> dict:
        self.view = view
        return {"rgb": view["rgb"][..., :3].copy(), "goal": self.goal_image}

    def labels(self) -> dict:
        """The teacher's labels for the observation that was returned last."""
        out = {}
        position, yaw = self._pose()
        if "depth" in self.wanted:
            out["depth"] = quantize_depth(self.view["depth"])
        if "pose" in self.wanted:
            seen = visibility(
                self.goal_points, self._camera(position), yaw, self.view["depth"], self.cfg.hfov
            )
            pose = relative_pose(position, yaw, self.episode.goal, self.episode.goal_yaw)
            out["pose"] = np.append(pose, np.float32(seen))
        if "reach" in self.wanted:
            out["reach"] = self._reachable(position, yaw)
        if "path" in self.wanted:
            out["path"] = np.float32(self.distance)
        return out

    def _reachable(self, position, yaw) -> np.ndarray:
        """1 where a cell's centre is floor that the agent can walk to within cfg.reach_walk."""
        finder = self.sim.pathfinder
        cells = reach_cells(position, yaw)
        out = np.zeros(cells.shape[:2], dtype=np.float32)
        for i in np.ndindex(out.shape):
            # The height margin accepts a step or a ramp, but not the floor below.
            if finder.is_navigable(cells[i].astype(np.float32), 0.5):
                out[i] = self.geodesic(position, cells[i]) <= self.cfg.reach_walk
        return out

    def step(self, action: int):
        """Returns observation, reward, done, info. The caller resets after done."""
        cfg = self.cfg
        self.steps += 1
        success = False
        reward = -cfg.slack
        if action == STOP:
            success = self.distance <= cfg.success_distance
            reward += cfg.success_reward * success
            view = self.sim.get_sensor_observations()
        else:
            view = self.sim.step(_SIM_ACTION[int(action)])
            self.collisions += bool(view.get("collided", False))
            position, _ = self._pose()
            self.path_length += float(np.linalg.norm(position - self.position))
            self.position = position
            distance = self.geodesic(position, self.episode.goal)
            if not math.isfinite(distance):  # momentarily off the navigation mesh
                distance = self.distance
            reward += self.distance - distance
            self.distance = distance
        done = action == STOP or self.steps >= cfg.max_episode_steps
        self.episode_return += reward

        info = {}
        if done:
            best = self.episode.distance
            position, yaw = self._pose()
            turn = self.episode.goal_yaw - yaw
            info = dict(
                scene=self.episode.scene,
                difficulty=self.episode.difficulty,
                success=float(success),
                spl=float(success) * best / max(best, self.path_length, 1e-6),
                start_distance=best,
                final_distance=self.distance,
                # How precisely it arrived: straight-line metres and degrees from the goal photo.
                stop_error=float(np.linalg.norm(position - np.asarray(self.episode.goal))),
                heading_error=abs(math.degrees(math.atan2(math.sin(turn), math.cos(turn)))),
                path_length=self.path_length,
                steps=self.steps,
                collisions=self.collisions,
                episode_return=self.episode_return,
            )
        return self._observation(view), float(reward), done, info

    def close(self) -> None:
        if self.sim is not None:
            self.sim.close()
            self.sim = None
            self.scene = None
