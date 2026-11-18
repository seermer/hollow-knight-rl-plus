"""Data-layer protocols (spec 03). Implementations live in ``data/``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from tensordict import TensorDict
from torch import Tensor

from .counters import CounterSnapshot
from .keys import Key
from .specs import Composite


@dataclass(frozen=True)
class SampleRequest:
    """A batch of ``[B, T]`` windows, ``T = past + L + future`` (01 §5).

    Each window is anchored at its first trained position: elements ``past`` to
    ``past + L - 1`` are the positions a program trains on.
    """

    batch_size: int
    window: int
    past: int = 0
    future: int = 0
    keys: tuple[Key, ...] | None = None  # load only these (plus what sampling itself needs)
    device: torch.device | str | None = None
    counters: CounterSnapshot | None = None  # for samplers that follow schedules (e.g. PER beta)

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.past < 0 or self.future < 0:
            raise ValueError(f"invalid {self}")
        if self.trained < 1:
            raise ValueError(
                f"window={self.window} leaves no trained position after past={self.past}, future={self.future}"
            )

    @property
    def trained(self) -> int:
        """``L``: positions trained per window."""
        return self.window - self.past - self.future


@runtime_checkable
class Buffer(Protocol):
    spec: Composite

    def extend(self, records: TensorDict) -> Tensor: ...  # returns storage indices
    def sample(self, request: SampleRequest) -> TensorDict: ...  # [B, T] window batch
    def update(self, index: Tensor, **fields: Tensor) -> None: ...  # priorities and other per-record fields
    def __len__(self) -> int: ...
    def clear(self) -> None: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, sd: dict) -> None: ...
