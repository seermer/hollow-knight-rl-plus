"""Learner → actor weight channel (spec 04 §4.2, 06 §8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from torch import Tensor


@dataclass
class WeightsPacket:
    version: int  # becomes behavior/policy_version
    state: dict[str, Tensor]  # acting modules only
    steps: dict[str, dict] = field(default_factory=dict)  # stateful acting-time steps, by name (04 §4.3)
    created_at: float = 0.0


class WeightSync(Protocol):
    def publish(self, model: Any, version: int, steps: dict[str, dict] | None = None) -> None: ...  # learner side
    def poll(self) -> WeightsPacket | None: ...  # actor side; never blocks
