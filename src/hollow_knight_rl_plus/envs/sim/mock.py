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
    """

    metadata = {"render_modes": []}  # noqa: RUF012 - Gymnasium's convention

    def __init__(self, num_actions: int = 3, size: int = 8, episode_length: int = 12, max_steps: int | None = None):
        super().__init__()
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
        return self._obs(), {}

    def step(self, action):
        reward = float(int(action) == self._good)
        self._t += 1
        self._good = int(self.np_random.integers(self.num_actions))
        terminated = self._t >= self.episode_length
        truncated = not terminated and self.max_steps is not None and self._t >= self.max_steps
        return self._obs(), reward, terminated, truncated, {}


def mock(
    num_actions: int = 3,
    size: int = 8,
    episode_length: int = 12,
    max_steps: int | None = None,
    seed: int | None = None,
) -> GymAdapter:
    """``MockEnv`` as an ``EnvAdapter``."""
    return GymAdapter(lambda: MockEnv(num_actions, size, episode_length, max_steps), seed=seed)
