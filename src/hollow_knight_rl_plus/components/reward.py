"""Game-agnostic reward terms and termination rules (spec 02 §5.2, §6). Configured by name:

reward:
  dealt: {_target_: SignalDelta, key: signals/boss/hp_frac, weight: -10.0}
  win:   {_target_: EventBonus, key: events/boss_killed, weight: 5.0}
termination:
  death:   {_target_: OnEvent, key: events/hero_died, reason: death}
  timeout: {_target_: StepLimit, max_steps: 3000}
"""

from __future__ import annotations

from typing import Literal

import torch
from tensordict import TensorDict
from torch import Tensor

from ..core import keys as K
from ..core.keys import Key, as_key
from ..core.reward import Termination, read


class SignalDelta:
    """``weight * (cur[key] - prev[key])``; 0 on the first record of an episode."""

    def __init__(self, key: Key, weight: float = 1.0, clip: float | None = None) -> None:
        self.key, self.weight, self.clip = as_key(key), float(weight), clip
        self.requires = (self.key, K.IS_INIT)

    def __call__(self, prev: TensorDict, cur: TensorDict) -> Tensor:
        delta = (read(cur, self.key).float() - read(prev, self.key).float()).reshape(cur.batch_size)
        if self.clip is not None:
            delta = delta.clamp(-self.clip, self.clip)
        return torch.where(read(cur, K.IS_INIT).reshape(cur.batch_size), torch.zeros_like(delta), delta)


class EventBonus:
    """``weight * cur[key]``: an event flag or amount that arrived with this observation."""

    def __init__(self, key: Key, weight: float = 1.0) -> None:
        self.key, self.weight = as_key(key), float(weight)
        self.requires = (self.key,)

    def __call__(self, prev: TensorDict, cur: TensorDict) -> Tensor:
        return read(cur, self.key).float().reshape(cur.batch_size)


class StepPenalty:
    """A constant per decision (``weight`` is usually negative); 0 on the first record."""

    def __init__(self, weight: float = -0.001) -> None:
        self.weight = float(weight)
        self.requires = (K.IS_INIT,)

    def __call__(self, prev: TensorDict, cur: TensorDict) -> Tensor:
        return (~read(cur, K.IS_INIT).reshape(cur.batch_size)).float()


class OnEvent:
    """Ends the episode when ``cur[key]`` is non-zero."""

    def __init__(
        self, key: Key, reason: str, kind: Literal["terminated", "truncated"] = "terminated", threshold: float = 0.0
    ) -> None:
        self.key, self.reason, self.kind, self.threshold = as_key(key), reason, kind, threshold
        self.requires = (self.key,)

    def __call__(self, cur: TensorDict, t: int) -> Termination | None:
        return Termination(self.kind, self.reason) if bool((read(cur, self.key) > self.threshold).any()) else None


class StepLimit:
    """Truncates after ``max_steps`` decisions (the record with ``t == max_steps`` is the last)."""

    def __init__(self, max_steps: int, reason: str = "timeout") -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.max_steps, self.reason = int(max_steps), reason
        self.requires: tuple = ()

    def __call__(self, cur: TensorDict, t: int) -> Termination | None:
        return Termination("truncated", self.reason) if t >= self.max_steps else None
