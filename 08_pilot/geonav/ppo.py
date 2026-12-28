"""Recurrent PPO with an optional teacher loss."""
import collections
import contextlib
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .config import Config
from .model import Policy
from .teachers import TEACHERS, shuffle


def gae(rewards, values, dones, last_value, gamma, lam):
    """Advantages for [T, N] tensors. dones[t] means the episode ended at step t."""
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        following = last_value if t == len(rewards) - 1 else values[t + 1]
        alive = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * following * alive - values[t]
        running = delta + gamma * lam * alive * running
        advantages[t] = running
    return advantages


class Trainer:
    def __init__(self, cfg: Config, envs, backbone=None):
        if cfg.num_envs % cfg.minibatches:
            raise ValueError("num_envs must be a multiple of minibatches")
        if cfg.aux_frames > cfg.rollout:
            raise ValueError("aux_frames cannot exceed rollout")
        self.cfg, self.envs = cfg, envs
        self.device = torch.device(cfg.device)

        # The policy and each random stream have their own seed, so that every arm starts from
        # the same weights and draws the same numbers whether or not it has a teacher.
        torch.manual_seed(cfg.seed)
        self.policy = Policy(cfg).to(self.device)
        self.teacher = None
        if cfg.teacher != "none":
            torch.manual_seed(cfg.seed + 10_000)
            encoder = self.policy.encoder
            extra = {"backbone": backbone} if cfg.teacher == "vggt" else {}
            self.teacher = TEACHERS[cfg.teacher](
                cfg, encoder.map_channels, encoder.map_size, **extra
            ).to(self.device)
        self.action_rng = torch.Generator(self.device).manual_seed(cfg.seed + 20_000)
        self.batch_rng = torch.Generator().manual_seed(cfg.seed + 30_000)
        self.teacher_rng = torch.Generator().manual_seed(cfg.seed + 40_000)

        self.parameters = list(self.policy.parameters())
        if self.teacher is not None:
            self.parameters += list(self.teacher.parameters())
        self.optimizer = torch.optim.Adam(self.parameters, lr=cfg.lr, eps=1e-5)

        self.steps = 0
        self.updates = 0
        self.seconds = 0.0
        self.aux_weight = None
        self.recent = collections.deque(maxlen=200)
        self.timer = collections.Counter()

    # ------------------------------------------------------------------ helpers

    @contextlib.contextmanager
    def clock(self, name):
        start = time.perf_counter()
        yield
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.timer[name] += time.perf_counter() - start

    def autocast(self):
        enabled = self.cfg.amp and self.device.type == "cuda"
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=enabled)

    def _tensors(self, obs):
        put = lambda x: torch.from_numpy(x).to(self.device, non_blocking=True)
        return put(obs["rgb"]), put(obs["goal"]), {k: put(v) for k, v in obs["labels"].items()}

    def curriculum_distance(self) -> float:
        cfg = self.cfg
        progress = min(1.0, self.steps / max(1.0, cfg.curriculum_fraction * cfg.total_steps))
        return cfg.curriculum_start + progress * (cfg.max_start_distance - cfg.curriculum_start)

    # ------------------------------------------------------------------ rollout

    def begin(self):
        """Start fresh episodes. Called once per process, also after a resume."""
        n = self.cfg.num_envs
        self.envs.call("max_distance", self.curriculum_distance())
        self.obs = self._tensors(self.envs.reset())
        self.previous = torch.zeros(n, dtype=torch.long, device=self.device)
        self.start = torch.ones(n, dtype=torch.bool, device=self.device)
        self.hidden = self.policy.initial_state(n, self.device)

    @torch.no_grad()
    def collect(self) -> dict:
        self.envs.call("max_distance", self.curriculum_distance())
        rows, labels = collections.defaultdict(list), collections.defaultdict(list)
        first_hidden = self.hidden
        for _ in range(self.cfg.rollout):
            rgb, goal, label = self.obs
            with self.clock("policy"), self.autocast():
                logits, value, self.hidden, _ = self.policy(
                    rgb[None], goal[None], self.previous[None], self.start[None], self.hidden
                )
                logp = logits[0].log_softmax(-1)
                action = torch.multinomial(logp.exp(), 1, generator=self.action_rng)
                chosen = logp.gather(1, action).squeeze(1)
                action = action.squeeze(1)
            with self.clock("simulator"):
                obs, reward, done, infos = self.envs.step(action.cpu().numpy())
            step = dict(rgb=rgb, goal=goal, previous=self.previous, start=self.start,
                        action=action, logp=chosen, value=value[0])  # fmt: skip
            for k, v in step.items():
                rows[k].append(v)
            for k, v in label.items():
                labels[k].append(v)
            done = torch.from_numpy(done).to(self.device)
            rows["reward"].append(torch.from_numpy(reward).to(self.device))
            rows["done"].append(done)
            self.obs = self._tensors(obs)
            self.start = done
            self.previous = (action + 1) * ~done
            self.recent.extend(i for i in infos if i)
        with self.autocast():
            rgb, goal, _ = self.obs
            last_value = self.policy(
                rgb[None], goal[None], self.previous[None], self.start[None], self.hidden
            )[1][0]

        batch = {k: torch.stack(v) for k, v in rows.items()}
        batch["hidden"] = first_hidden
        batch["advantage"] = gae(
            batch["reward"], batch["value"], batch["done"], last_value,
            self.cfg.gamma, self.cfg.gae_lambda,
        )  # fmt: skip
        batch["return"] = batch["advantage"] + batch["value"]
        if self.teacher is not None:
            with self.clock("teacher"):
                self._add_targets(batch, {k: torch.stack(v) for k, v in labels.items()})
        self.steps += self.cfg.rollout * self.cfg.num_envs
        return batch

    def _add_targets(self, batch, labels):
        """Choose the supervised frames and compute their targets once per rollout."""
        T, N, K = self.cfg.rollout, self.cfg.num_envs, self.cfg.aux_frames
        frames = torch.rand(T, N, generator=self.teacher_rng).argsort(0)[:K].to(self.device)
        env = torch.arange(N, device=self.device)
        pick = lambda x: x[frames, env].flatten(0, 1)
        targets = self.teacher.targets(
            pick(batch["rgb"]), pick(batch["goal"]), {k: pick(v) for k, v in labels.items()}
        )
        if self.cfg.shuffle_targets:
            targets = shuffle(targets, self.teacher_rng)
        batch["frames"] = frames
        batch["targets"] = {k: v.unflatten(0, (K, N)) for k, v in targets.items()}

    # ------------------------------------------------------------------ update

    def losses(self, batch, envs):
        """PPO loss, teacher loss (or None), the feature map, and numbers for the log."""
        cfg = self.cfg
        get = lambda k: batch[k][:, envs]
        with self.autocast():
            logits, value, _, fmap = self.policy(
                get("rgb"), get("goal"), get("previous"), get("start"), batch["hidden"][:, envs]
            )
            aux = None
            if self.teacher is not None:
                column = torch.arange(len(envs), device=self.device)
                chosen = fmap[batch["frames"][:, envs], column].flatten(0, 1)
                targets = {k: v[:, envs].flatten(0, 1) for k, v in batch["targets"].items()}
                aux = self.teacher.loss(chosen, targets)

        logp_all = logits.log_softmax(-1)
        logp = logp_all.gather(-1, get("action")[..., None]).squeeze(-1)
        ratio = (logp - get("logp")).exp()
        advantage = get("advantage")
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-5)
        policy_loss = -torch.min(
            ratio * advantage, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * advantage
        ).mean()
        value_loss = 0.5 * (value - get("return")).pow(2).mean()
        entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
        ppo = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
        log = dict(policy_loss=policy_loss, value_loss=value_loss, entropy=entropy,
                   clip_fraction=((ratio - 1).abs() > cfg.clip).float().mean())  # fmt: skip
        return ppo, aux, fmap, log

    def _balance(self, ppo, aux, fmap) -> float:
        """Set the teacher weight from the two gradients at the shared feature map."""
        norm = lambda loss: torch.autograd.grad(loss, fmap, retain_graph=True)[0].float().norm()
        g_ppo, g_aux = norm(ppo).item(), norm(aux).item()
        if self.cfg.aux_grad_ratio > 0 and g_aux > 0:
            wanted = min(self.cfg.aux_grad_ratio * g_ppo / g_aux, self.cfg.aux_max_weight)
            old = self.aux_weight
            self.aux_weight = wanted if old is None else 0.9 * old + 0.1 * wanted
        elif self.aux_weight is None:
            self.aux_weight = self.cfg.aux_coef
        return self.aux_weight * g_aux / max(g_ppo, 1e-12)

    def update(self, batch) -> dict:
        cfg = self.cfg
        totals, count = collections.Counter(), 0
        ratio = None
        with self.clock("update"):
            for _ in range(cfg.epochs):
                order = torch.randperm(cfg.num_envs, generator=self.batch_rng).to(self.device)
                for envs in order.chunk(cfg.minibatches):
                    ppo, aux, fmap, log = self.losses(batch, envs)
                    loss = ppo
                    if aux is not None:
                        if ratio is None:
                            ratio = self._balance(ppo, aux, fmap)
                        loss = ppo + self.aux_weight * aux
                        log["teacher_loss"] = aux
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"loss is {loss.item()} at step {self.steps}")
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    # Clipped apart, so a large gradient in a teacher head cannot shrink the
                    # policy's step.
                    log["grad_norm"] = nn.utils.clip_grad_norm_(
                        self.policy.parameters(), cfg.max_grad_norm
                    )
                    if self.teacher is not None:
                        nn.utils.clip_grad_norm_(self.teacher.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()
                    for k, v in log.items():
                        totals[k] += v.item()
                    count += 1
        self.updates += 1
        out = {k: v / count for k, v in totals.items()}
        if ratio is not None:
            out.update(teacher_weight=self.aux_weight, teacher_grad_ratio=ratio)
        return out

    # ------------------------------------------------------------------ run

    def state(self) -> dict:
        return dict(
            config=vars(self.cfg),
            policy=self.policy.state_dict(),
            teacher=None if self.teacher is None else self.teacher.state_dict(),
            optimizer=self.optimizer.state_dict(),
            steps=self.steps,
            updates=self.updates,
            seconds=self.seconds,
            aux_weight=self.aux_weight,
            recent=list(self.recent),
            rng=[g.get_state() for g in (self.action_rng, self.batch_rng, self.teacher_rng)],
        )

    def load(self, state: dict):
        # Where a run happens may change between jobs. What it computes may not.
        free = {"out", "gpu", "device", "save_every", "log_every", "vggt_batch"}
        ours = vars(self.cfg)
        changed = [k for k in ours if k not in free and ours[k] != state["config"].get(k)]
        if changed:
            raise ValueError(f"cannot resume: these settings changed: {changed}")
        self.policy.load_state_dict(state["policy"])
        if self.teacher is not None:
            self.teacher.load_state_dict(state["teacher"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.steps, self.updates = state["steps"], state["updates"]
        self.seconds, self.aux_weight = state["seconds"], state["aux_weight"]
        self.recent.extend(state["recent"])
        for g, s in zip((self.action_rng, self.batch_rng, self.teacher_rng), state["rng"]):
            g.set_state(s)

    def train(self):
        cfg = self.cfg
        os.makedirs(cfg.out, exist_ok=True)
        log_path = os.path.join(cfg.out, "log.jsonl")
        self.begin()
        while self.steps < cfg.total_steps:
            tick = time.perf_counter()
            self.timer.clear()
            before = self.steps
            row = self.update(self.collect())
            elapsed = time.perf_counter() - tick
            self.seconds += elapsed
            if self.updates % cfg.log_every == 0:
                row.update(
                    steps=self.steps,
                    hours=self.seconds / 3600,
                    steps_per_second=(self.steps - before) / elapsed,
                    max_start_distance=self.curriculum_distance(),
                    **{f"seconds_{k}": v for k, v in self.timer.items()},
                    **self.recent_results(),
                )
                with open(log_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(" ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
            crossed = self.steps // cfg.save_every > before // cfg.save_every
            if crossed or self.steps >= cfg.total_steps:
                self.save()

    def recent_results(self) -> dict:
        if not self.recent:
            return {}
        keys = ("success", "spl", "steps", "final_distance", "episode_return")
        return {f"episode_{k}": float(np.mean([i[k] for i in self.recent])) for k in keys}

    def save(self):
        write(self.state(), os.path.join(self.cfg.out, "last.pt"))
        # The deployed policy alone: no teacher, no optimiser.
        small = dict(config=vars(self.cfg), policy=self.policy.state_dict(), steps=self.steps)
        write(small, os.path.join(self.cfg.out, f"policy_{self.steps}.pt"))


def write(state, path):
    """Never leave a half-written checkpoint behind if the job is killed."""
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
