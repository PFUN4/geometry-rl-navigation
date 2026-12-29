"""All settings of a run. An arm may only change the fields listed in ARMS."""
import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Config:
    # what is being compared
    arm: str = "A"
    teacher: str = "none"  # none | depth | vggt | route | pose | reach | path
    shuffle_targets: bool = False
    seed: int = 0

    # task (Monaci et al. 2025 and DEBiT: 112x112 RGB, 0.25 m, 10 degrees, 1 m, 1000 steps)
    image_size: int = 112
    hfov: float = 90.0
    camera_height: float = 1.25
    agent_radius: float = 0.1
    agent_height: float = 1.5
    forward_step: float = 0.25
    turn_angle: float = 10.0
    allow_sliding: bool = False
    success_distance: float = 1.0
    max_episode_steps: int = 1000
    min_start_distance: float = 1.0
    max_start_distance: float = 10.0
    # training starts on short goals; the limit grows linearly to max_start_distance
    curriculum_start: float = 3.0
    curriculum_fraction: float = 0.3
    episodes_per_scene: int = 20
    success_reward: float = 10.0
    slack: float = 0.01

    # network
    network: str = "resnet"  # resnet: from scratch | dune: frozen DUNE encoder
    base_channels: int = 64
    feature_dim: int = 128
    hidden_dim: int = 128
    gru_layers: int = 2
    action_embedding: int = 32
    dune_weights: str = "weights/dune_vitsmall14_336.pth"  # "random-debug" is for tests
    fusion_dim: int = 192  # the trainable layers that compare the view with the goal
    fusion_blocks: int = 2
    fusion_heads: int = 6

    # PPO
    total_steps: int = 10_000_000
    num_envs: int = 32
    rollout: int = 64
    epochs: int = 2
    minibatches: int = 2
    lr: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    amp: bool = True

    # teacher loss, identical for every teacher
    aux_frames: int = 8  # supervised frames per environment per rollout
    # The teacher loss is rescaled so that its gradient at the shared feature map is this
    # fraction of the PPO gradient there. Teachers with different loss units then push the
    # encoder equally hard. A teacher with several parts gives each part an equal share.
    # 0 turns this off and uses aux_coef as a fixed weight.
    aux_grad_ratio: float = 0.5
    aux_coef: float = 1.0
    aux_max_weight: float = 100.0
    visibility_threshold: float = 0.2
    max_depth: float = 10.0  # goal pixels beyond this do not count towards visibility
    reach_walk: float = 6.0  # floor counts as reachable within this walking distance, in metres
    vggt_weights: str = "facebook/VGGT-1B"  # "random-debug" is an untrained stand-in for tests
    vggt_image_size: int = 224
    vggt_grid: int = 8
    vggt_layer: int = -1
    vggt_pair: bool = True  # show VGGT the current view and the goal together
    vggt_batch: int = 32

    # run
    out: str = "runs/debug"
    scenes: List[str] = field(default_factory=list)
    gpu: int = 0  # -1 renders on the CPU
    device: str = "cuda"
    save_every: int = 500_000
    log_every: int = 1  # in updates


# The only differences between arms. tests/test_arms.py enforces this.
ARMS = {
    "A": dict(teacher="none", shuffle_targets=False),
    # Surface geometry
    "C": dict(teacher="depth", shuffle_targets=False),
    "D": dict(teacher="vggt", shuffle_targets=False),
    # Route geometry: the proposed teacher, then each of its parts alone
    "R": dict(teacher="route", shuffle_targets=False),
    "B": dict(teacher="pose", shuffle_targets=False),
    "N": dict(teacher="reach", shuffle_targets=False),
    "H": dict(teacher="path", shuffle_targets=False),
    # The control: the same teacher with every target moved to another frame
    "F": dict(teacher="route", shuffle_targets=True),
}

# What the simulator has to work out for each teacher. VGGT makes its own targets from the images.
LABELS = {
    "none": (),
    "vggt": (),
    "depth": ("depth",),
    "pose": ("pose",),
    "reach": ("reach",),
    "path": ("path",),
    "route": ("pose", "reach", "path"),
    "probe": ("depth", "pose", "reach", "path"),  # not a teacher, see probe.py
}


def make_config(arm: str, control_teacher: Optional[str] = None, **overrides) -> Config:
    locked = {"arm", "teacher", "shuffle_targets"} & set(overrides)
    if locked:
        raise ValueError(f"{sorted(locked)} are set by the arm, not by an override")
    settings = dict(ARMS[arm])
    if control_teacher is not None:
        if arm != "F":
            raise ValueError("control_teacher applies to arm F only")
        settings["teacher"] = control_teacher
    if overrides.get("network") == "dune":
        overrides.setdefault("image_size", 224)  # 16 x 16 patches of 14 pixels
    return Config(arm=arm, **settings, **overrides)


def parse_overrides(pairs: List[str]) -> dict:
    """Turn ["lr=1e-4", "amp=false"] into typed values for make_config."""
    types = {f.name: f.type for f in dataclasses.fields(Config)}
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or key not in types:
            raise ValueError(f"unknown setting {pair!r}")
        kind = types[key]
        if kind is bool:
            if value.lower() not in ("true", "false"):
                raise ValueError(f"{key} must be true or false")
            out[key] = value.lower() == "true"
        elif kind in (int, float, str):
            out[key] = kind(float(value)) if kind is int and "e" in value.lower() else kind(value)
        else:
            raise ValueError(f"{key} cannot be set on the command line")
    return out
