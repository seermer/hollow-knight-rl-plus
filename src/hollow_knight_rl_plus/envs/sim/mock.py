"""``MockEnv``: a fast, deterministic pixel env with a learnable task (spec 02 §9)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from ..base.gym_adapter import GymAdapter


class MockEnv(gym.Env):
    """Each frame's brightness says which action pays 1 on this step; the others pay 0.

    The optimal return is ``episode_length``, a uniformly random policy gets
    ``episode_length / num_actions``. Episodes terminate after ``episode_length`` steps, or are
    truncated at ``max_steps`` if that is smaller (to exercise truncation).

    With ``delay = d > 0`` the paying action is the one the frame showed ``d`` steps earlier (the current frame's
    in the first ``d`` steps): a memory task, unsolvable from the current frame alone (recurrent path, 04 §1.1).
    """

    metadata = {"render_modes": []}  # noqa: RUF012 - Gymnasium's convention

    def __init__(
        self,
        num_actions: int = 3,
        size: int = 8,
        episode_length: int = 12,
        max_steps: int | None = None,
        delay: int = 0,
    ):
        super().__init__()
        self.delay = delay
        self._shown: list[int] = []
        if not 2 <= num_actions <= 8:
            raise ValueError("num_actions must be in [2, 8] so brightness levels stay distinct")
        self.num_actions, self.size, self.episode_length, self.max_steps = num_actions, size, episode_length, max_steps
        self.observation_space = gym.spaces.Box(0, 255, (size, size), dtype=np.uint8)
        self.action_space = gym.spaces.Discrete(num_actions)
        self._good = 0
        self._t = 0

    def _obs(self) -> np.ndarray:
        level = 20 + self._good * (220 // (self.num_actions - 1))
        return np.full((self.size, self.size), level, dtype=np.uint8)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._t = 0
        self._good = int(self.np_random.integers(self.num_actions))
        self._shown = [self._good]
        return self._obs(), {}

    def step(self, action):
        pays = self._shown[-1 - self.delay] if len(self._shown) > self.delay else self._shown[0]
        reward = float(int(action) == pays)
        self._t += 1
        self._good = int(self.np_random.integers(self.num_actions))
        self._shown.append(self._good)
        terminated = self._t >= self.episode_length
        truncated = not terminated and self.max_steps is not None and self._t >= self.max_steps
        return self._obs(), reward, terminated, truncated, {}


def mock(
    num_actions: int = 3,
    size: int = 8,
    episode_length: int = 12,
    max_steps: int | None = None,
    seed: int | None = None,
    delay: int = 0,
) -> GymAdapter:
    """``MockEnv`` as an ``EnvAdapter``."""
    return GymAdapter(lambda: MockEnv(num_actions, size, episode_length, max_steps, delay), seed=seed)


class HybridMockEnv(gym.Env):
    """A hybrid-action version of ``MockEnv`` (02 §9: exercises hybrid fields): the action is a type and a
    duration per type, ``{type: Discrete(N), duration: Box(low, high, (N,))}``, as ``Parameterized`` codecs give.

    The left half of each frame says which type pays, the right half which duration it wants (the centre of one of
    ``levels`` equal parts of ``[low, high]``). The reward is ``1 - |duration[type] - wanted| / (high - low)`` for the
    paying type, else 0; only the chosen type's duration matters. A perfect policy gets ``episode_length``; a
    uniformly random one about ``episode_length * 2 / (3 N)``, and the right type with random durations about
    ``episode_length * 2 / 3``.
    """

    metadata = {"render_modes": []}  # noqa: RUF012 - Gymnasium's convention

    def __init__(
        self,
        num_types: int = 3,
        size: int = 8,
        episode_length: int = 12,
        low: float = 0.0,
        high: float = 1.0,
        levels: int = 3,
    ):
        super().__init__()
        if not 2 <= num_types <= 8 or not 2 <= levels <= 8 or not low < high:
            raise ValueError("need 2 <= num_types, levels <= 8 and low < high")
        self.num_types, self.size, self.episode_length, self.levels = num_types, size, episode_length, levels
        self.low, self.high = float(low), float(high)
        self.observation_space = gym.spaces.Box(0, 255, (size, size), dtype=np.uint8)
        self.action_space = gym.spaces.Dict(
            type=gym.spaces.Discrete(num_types),
            duration=gym.spaces.Box(self.low, self.high, (num_types,), dtype=np.float32),
        )
        self._good, self._want, self._t = 0, 0, 0

    def wanted(self) -> float:
        return self.low + (self._want + 0.5) * (self.high - self.low) / self.levels

    def _draw(self) -> None:
        self._good = int(self.np_random.integers(self.num_types))
        self._want = int(self.np_random.integers(self.levels))

    def _obs(self) -> np.ndarray:
        obs = np.empty((self.size, self.size), dtype=np.uint8)
        obs[:, : self.size // 2] = 20 + self._good * (220 // (self.num_types - 1))
        obs[:, self.size // 2 :] = 20 + self._want * (220 // (self.levels - 1))
        return obs

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._t = 0
        self._draw()
        return self._obs(), {}

    def step(self, action):
        kind = int(action["type"])
        duration = float(np.clip(np.asarray(action["duration"]).reshape(-1)[kind], self.low, self.high))
        reward = 0.0
        if kind == self._good:
            reward = 1.0 - abs(duration - self.wanted()) / (self.high - self.low)
        self._t += 1
        self._draw()
        return self._obs(), reward, self._t >= self.episode_length, False, {}


def mock_hybrid(
    num_types: int = 3,
    size: int = 8,
    episode_length: int = 12,
    low: float = 0.0,
    high: float = 1.0,
    levels: int = 3,
    seed: int | None = None,
) -> GymAdapter:
    """``HybridMockEnv`` as an ``EnvAdapter``: ``action/type`` and ``action/duration``."""
    return GymAdapter(lambda: HybridMockEnv(num_types, size, episode_length, low, high, levels), seed=seed)
