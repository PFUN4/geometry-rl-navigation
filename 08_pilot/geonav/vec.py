"""Run environments in separate processes. habitat-sim needs one process per simulator."""
import multiprocessing as mp
import traceback
from typing import Callable, List

import numpy as np


def stack(observations: List[dict]) -> dict:
    return {k: np.stack([o[k] for o in observations]) for k in ("rgb", "goal")}


def _handle(env, command, data):
    if command == "step":
        obs, reward, done, info = env.step(data)
        if done:
            obs = env.reset()
        return obs, reward, done, info
    if command == "step_once":  # evaluation picks the next episode itself
        return env.step(*data)
    if command == "reset":
        return env.reset(*data)
    if command == "max_distance":
        env.max_distance = data
        return None
    return getattr(env, command)(*data)


def _worker(pipe, make_env):
    env = None
    try:
        env = make_env()
        pipe.send(("ok", None))
        while True:
            command, data = pipe.recv()
            if command == "close":
                break
            pipe.send(("ok", _handle(env, command, data)))
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        if env is not None:
            env.close()


class VecEnv:
    """step() starts a new episode by itself when one ends."""

    def __init__(self, make_envs: List[Callable]):
        ctx = mp.get_context("spawn")  # a forked process cannot create an EGL context safely
        self.pipes, self.processes = [], []
        for make_env in make_envs:
            ours, theirs = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(theirs, make_env), daemon=True)
            p.start()
            theirs.close()
            self.pipes.append(ours)
            self.processes.append(p)
        for i in range(len(self)):
            self.receive(i)

    def __len__(self):
        return len(self.pipes)

    def send(self, i: int, command: str, data=()):
        self.pipes[i].send((command, data))

    def receive(self, i: int):
        try:
            status, value = self.pipes[i].recv()
        except (EOFError, ConnectionResetError):
            self.processes[i].join(1)
            raise RuntimeError(
                f"environment {i} died with exit code {self.processes[i].exitcode}. "
                "On a GPU machine this is usually an EGL or out-of-memory failure."
            ) from None
        if status == "error":
            raise RuntimeError(f"environment {i} failed:\n{value}")
        return value

    def call(self, command: str, data=()) -> list:
        for i in range(len(self)):
            self.send(i, command, data)
        return [self.receive(i) for i in range(len(self))]

    def reset(self) -> dict:
        return stack(self.call("reset"))

    def labels(self, chosen) -> list:
        """Teacher labels of the current observation, for the chosen environments only."""
        for i in chosen:
            self.send(i, "labels")
        return [self.receive(i) for i in chosen]

    def step(self, actions):
        for i, a in enumerate(actions):
            self.send(i, "step", int(a))
        obs, rewards, dones, infos = zip(*(self.receive(i) for i in range(len(self))))
        return (
            stack(list(obs)),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=bool),
            list(infos),
        )

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.processes:
            p.join(10)
            if p.is_alive():
                p.terminate()


class SerialVecEnv(VecEnv):
    """Same interface in one process, for environments that do not use habitat-sim."""

    def __init__(self, make_envs: List[Callable]):
        self.envs = [m() for m in make_envs]
        self.pipes = self.envs  # for __len__
        self._out = [None] * len(self.envs)

    def send(self, i, command, data=()):
        self._out[i] = _handle(self.envs[i], command, data)

    def receive(self, i):
        return self._out[i]

    def close(self):
        for e in self.envs:
            e.close()
