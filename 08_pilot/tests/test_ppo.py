import pytest
import torch

from geonav.model import Policy
from geonav.ppo import Trainer, gae


def test_gae_against_hand_computed_values():
    r = torch.tensor([[1.0], [2.0], [3.0]])
    v = torch.tensor([[0.5], [1.0], [1.5]])
    done = torch.tensor([[False], [True], [False]])
    adv = gae(r, v, done, torch.tensor([2.0]), 0.9, 0.8)
    d2 = 3 + 0.9 * 2 - 1.5
    d1 = 2 - 1.0  # episode ends here: no value or advantage from step 2
    d0 = 1 + 0.9 * 1.0 - 0.5
    torch.testing.assert_close(adv[:, 0], torch.tensor([d0 + 0.72 * d1, d1, d2]))


@pytest.mark.parametrize("network", ["resnet", "dune"])
def test_sequence_matches_step_by_step_with_resets(small, network):
    """The update must see the same hidden states as the rollout did."""
    cfg = small(network=network, image_size=112)
    torch.manual_seed(0)
    policy = Policy(cfg)
    T, N = 6, 3
    images = (torch.randint(0, 256, (T * N, 112, 112, 3), dtype=torch.uint8) for _ in range(2))
    rgb, goal = (policy.look(x).unflatten(0, (T, N)) for x in images)
    prev = torch.randint(0, 5, (T, N))
    start = torch.zeros(T, N, dtype=torch.bool)
    start[2, 1] = start[4, 0] = start[0, 2] = True
    h0 = torch.randn(cfg.gru_layers, N, cfg.hidden_dim)
    with torch.no_grad():
        logits, values, last, *_ = policy(rgb, goal, prev, start, h0)
        h, steps = h0, []
        for t in range(T):
            one, v, h, *_ = policy(rgb[t][None], goal[t][None], prev[t][None], start[t][None], h)
            steps.append(one[0])
    torch.testing.assert_close(logits, torch.stack(steps), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(last, h, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("network", ["resnet", "dune"])
def test_first_pass_reproduces_rollout_probabilities(small, cue_envs, network):
    cfg = small("A", network=network, rollout=12)  # episodes last 8 steps, so there is a restart inside
    t = Trainer(cfg, cue_envs(cfg))
    t.begin()
    t.collect()
    batch = t.collect()  # starts from a hidden state that is not zero
    logits = t.policy(
        batch["view"], batch["goal"], batch["previous"], batch["start"], batch["hidden"]
    )[0]
    logp = logits.log_softmax(-1).gather(-1, batch["action"][..., None]).squeeze(-1)
    torch.testing.assert_close(logp, batch["logp"], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("network,size", [("resnet", 32), ("dune", 28)])
def test_ppo_learns_the_cue_task(small, cue_envs, network, size):
    cfg = small("A", network=network, num_envs=16, rollout=16, total_steps=1, lr=1e-3,
                image_size=size)  # fmt: skip
    t = Trainer(cfg, cue_envs(cfg))
    t.begin()
    for _ in range(40):
        t.update(t.collect())
    score = t.recent_results()["episode_success"]
    assert score > 0.7, score  # chance is 0.25


def test_resume_restores_everything_and_rejects_changes(small, cue_envs, tmp_path):
    cfg = small("C", total_steps=48, save_every=32, out=str(tmp_path))
    a = Trainer(cfg, cue_envs(cfg))
    a.train()
    assert a.steps == 48
    saved = torch.load(tmp_path / "last.pt", weights_only=True)

    b = Trainer(cfg, cue_envs(cfg))
    b.load(saved)
    assert (b.steps, b.updates, b.aux_weight) == (a.steps, a.updates, a.aux_weight)
    # The same next update from the same data gives the same weights.
    batches = []
    for t in (a, b):
        t.envs = cue_envs(cfg, offset=5)
        t.begin()
        t.update(t.collect())
        batches.append(t)
    for x, y in zip(batches[0].parameters, batches[1].parameters):
        torch.testing.assert_close(x, y)

    other = Trainer(small("C", total_steps=48, lr=1e-3), cue_envs(cfg))
    try:
        other.load(saved)
    except ValueError as e:
        assert "lr" in str(e)
    else:
        raise AssertionError("a changed learning rate was accepted")


def test_deployed_checkpoint_has_no_teacher(small, cue_envs, tmp_path):
    cfg = small("D", total_steps=16, out=str(tmp_path))
    Trainer(cfg, cue_envs(cfg)).train()
    files = list(tmp_path.glob("policy_*.pt"))
    assert [f.name for f in files] == ["policy_16.pt"]
    saved = torch.load(files[0], weights_only=True)
    assert set(saved) == {"config", "policy", "steps"}
    assert set(saved["policy"]) == set(Policy(cfg).state_dict())


def test_a_finished_run_can_be_made_longer(small, cue_envs):
    cfg = small("A", total_steps=100)
    t = Trainer(cfg, cue_envs(cfg))
    state = {**t.state(), "steps": 100}
    Trainer(small("A", total_steps=300), cue_envs(cfg)).load(state)
    # Here the longer run would still be on short goals, so it is a different training schedule.
    with pytest.raises(ValueError, match="total_steps"):
        Trainer(small("A", total_steps=400), cue_envs(cfg)).load(state)


def test_the_goal_photo_follows_each_new_episode(small, cue_envs):
    cfg = small("A", network="dune", rollout=12)
    t = Trainer(cfg, cue_envs(cfg))
    t.begin()
    batch = t.collect()  # episodes last 8 steps, so there is a restart inside
    goals = batch["goal"]
    same = (goals[1:] == goals[:-1]).flatten(2).all(-1)
    assert same[~batch["start"][1:]].all()
    torch.testing.assert_close(t.goal_view, t.policy.look(t.goal))
