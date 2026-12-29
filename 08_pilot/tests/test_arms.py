"""The arms must differ in the teacher and in nothing else."""
import pytest
import torch

from geonav.config import ARMS, make_config, parse_overrides
from geonav.model import Policy
from geonav.ppo import Trainer
from geonav.teachers import TEACHERS, PoseTeacher, shuffle

ARM_OF = {"pose": "B", "depth": "C", "vggt": "D", "path": "H", "reach": "N", "route": "R"}
both_networks = pytest.mark.parametrize("network", ["resnet", "dune"])


def test_arms_change_only_the_teacher():
    base = vars(make_config("A"))
    for arm in ARMS:
        cfg = vars(make_config(arm))
        assert {k for k in cfg if cfg[k] != base[k]} <= {"arm", "teacher", "shuffle_targets"}
    with pytest.raises(ValueError):
        make_config("A", teacher="depth")


def test_command_line_overrides():
    out = parse_overrides(["lr=1e-4", "amp=false", "total_steps=1e6", "vggt_layer=-2"])
    assert out == {"lr": 1e-4, "amp": False, "total_steps": 1_000_000, "vggt_layer": -2}
    for bad in ("nope=1", "amp=0", "lr"):
        with pytest.raises(ValueError):
            parse_overrides([bad])


@both_networks
def test_same_seed_gives_same_start_and_same_first_rollout(small, cue_envs, network):
    reference = None
    for arm in ARMS:
        cfg = small(arm, network=network)
        t = Trainer(cfg, cue_envs(cfg))
        weights = torch.cat([p.detach().flatten() for p in t.policy.parameters()])
        t.begin()
        now = (weights, t.collect()["action"])
        if reference is None:
            reference = now
        assert torch.equal(now[0], reference[0]) and torch.equal(now[1], reference[1])


@both_networks
@pytest.mark.parametrize("name", TEACHERS)
def test_teacher_trains_vision_and_memory_but_not_the_decisions(small, cue_envs, name, network):
    cfg = small(ARM_OF[name], network=network)
    t = Trainer(cfg, cue_envs(cfg))
    t.begin()
    batch = t.collect()
    _, aux, _, _ = t.losses(batch, torch.arange(cfg.num_envs))
    sum(aux.values()).backward()
    for part, p in t.policy.named_parameters():
        touched = p.grad is not None and p.grad.abs().sum() > 0
        assert touched != part.startswith(("actor.", "critic.")), part


@pytest.mark.parametrize("name", TEACHERS)
def test_teacher_loss_falls_on_a_fixed_batch(small, name):
    cfg = small(ARM_OF[name])
    torch.manual_seed(0)
    policy = Policy(cfg)
    encoder = policy.encoder
    teacher = TEACHERS[name](cfg, encoder.map_channels, encoder.map_size)
    rgb, goal = (torch.randint(0, 256, (8, 112, 112, 3), dtype=torch.uint8) for _ in range(2))
    labels = {"depth": torch.randint(-1, 8, (8, 4, 4)), "pose": torch.rand(8, 6),
              "path": 10 * torch.rand(8), "reach": torch.rand(8, 8, 8).round()}  # fmt: skip
    memory = torch.zeros(8, cfg.hidden_dim)
    targets = teacher.targets(rgb, goal, labels)
    params = [*encoder.parameters(), *teacher.parameters()]
    opt = torch.optim.Adam(params, 1e-3)
    losses = []
    for _ in range(30):
        loss = sum(teacher.loss(encoder(rgb, goal), memory, targets).values())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.85 * losses[0], losses


def test_pose_error_counts_only_when_the_goal_is_visible(small):
    cfg = small("B")
    teacher = PoseTeacher(cfg, 8, 4)
    loss = lambda pose: teacher.loss(torch.zeros(2, 8, 4, 4), torch.zeros(2, 128), {"pose": pose})
    near, far = torch.zeros(2, 6), torch.zeros(2, 6)
    far[:, :5] = 100.0
    hidden = loss(near)["pose"]
    assert torch.equal(hidden, loss(far)["pose"])
    far[0, 5] = 0.5
    assert loss(far)["pose"] > hidden + 100


def test_depth_holes_do_not_count(small):
    teacher = TEACHERS["depth"](small("C"), 8, 4)
    fmap, memory = torch.randn(3, 8, 4, 4), torch.randn(3, 128)
    holes = torch.full((3, 4, 4), -1)
    assert teacher.loss(fmap, memory, {"depth": holes})["depth"] == 0
    one = holes.clone()
    one[1, 2, 3] = 5
    logits = teacher.read(fmap, memory).view(3, 4, 4, 8)[1, 2, 3]
    expected = -logits.log_softmax(-1)[5]
    torch.testing.assert_close(teacher.loss(fmap, memory, {"depth": one})["depth"], expected)


def test_large_head_gradient_does_not_shrink_the_policy_step(small, cue_envs):
    """Only the size of the head's own gradient differs between the two runs."""
    norms = []
    for scale in (1.0, 1e6):
        cfg = small("C")
        t = Trainer(cfg, cue_envs(cfg))
        for p in t.teacher.parameters():
            p.register_hook(lambda g, scale=scale: g * scale)
        t.begin()
        batch = t.collect()
        t.optimizer.step = lambda: None
        t.update(batch)
        norms.append(torch.stack([p.grad.norm() for p in t.policy.parameters()]))
    torch.testing.assert_close(norms[0], norms[1])


def test_shuffle_keeps_the_values_and_moves_every_frame():
    g = torch.Generator().manual_seed(0)
    x = {"a": torch.arange(50), "b": torch.arange(50) * 2}
    out = shuffle(x, g)
    assert sorted(out["a"].tolist()) == list(range(50))
    assert (out["a"] != x["a"]).all()
    assert torch.equal(out["b"], out["a"] * 2)


@both_networks
def test_teacher_gradient_is_scaled_to_the_requested_ratio(small, cue_envs, network):
    for arm in "BCDFHNR":
        cfg = small(arm, network=network, aux_grad_ratio=0.5, aux_max_weight=1e9)
        t = Trainer(cfg, cue_envs(cfg))
        t.begin()
        assert abs(t.update(t.collect())["teacher_grad_ratio"] - 0.5) < 1e-4


def test_route_parts_push_equally_hard(small, cue_envs):
    cfg = small("R", aux_max_weight=1e9)
    t = Trainer(cfg, cue_envs(cfg))
    t.begin()
    ppo, aux, fmap, _ = t.losses(t.collect(), torch.arange(cfg.num_envs))
    t._balance(ppo, aux, fmap)
    assert set(t.aux_weight) == {"pose", "reach", "path"}
    sizes = [
        t.aux_weight[k] * torch.autograd.grad(x, fmap, retain_graph=True)[0].norm()
        for k, x in aux.items()
    ]
    torch.testing.assert_close(torch.stack(sizes), sizes[0].expand(3), rtol=1e-3, atol=0)


def test_targets_belong_to_the_frames_that_the_teacher_reads(small, cue_envs):
    """The cue environment's walking distance encodes the goal's colour and the view's brightness."""
    colours = torch.tensor([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)])
    for arm, matches in [("R", True), ("F", False)]:
        cfg = small(arm, num_envs=4, rollout=12)
        t = Trainer(cfg, cue_envs(cfg))
        t.begin()
        batch = t.collect()
        pick = lambda x: x[batch["frames"], torch.arange(4)][:, :, 0, 0]
        colour = (pick(batch["goal"])[:, :, None] == colours).all(-1).float().argmax(-1)
        shown = 10 * colour + pick(batch["view"])[..., 0].long() - 100
        assert torch.equal(shown, batch["targets"]["path"].long()) == matches
