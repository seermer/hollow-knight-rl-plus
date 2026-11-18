"""Data sources: what programs sample from (spec 03 §2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from tensordict import TensorDict

from ..core import keys as K
from ..core.data import Buffer, SampleRequest
from ..core.specs import Binary, Composite, Unbounded


def window_spec(record_spec: Composite) -> Composite:
    """Spec of windows sampled from a buffer of ``record_spec`` records: the records plus sampling keys."""
    return (
        record_spec.set(K.MASK_OBSERVED, Binary())
        .set(K.INFO_INDEX, Unbounded((), torch.int64))
        .set(K.INFO_PRIORITY_WEIGHT, Unbounded())
    )


class BufferSource:
    """Samples windows from a ``Buffer``; priority feedback goes back to it."""

    def __init__(self, buffer: Buffer) -> None:
        self.buffer = buffer
        self.spec = window_spec(buffer.spec)

    @classmethod
    def describe(cls, cfg: Any, env_spec: Composite, sources: Mapping[str, Composite]) -> Composite:
        return window_spec(env_spec)

    def sample(self, request: SampleRequest) -> TensorDict:
        return self.buffer.sample(request)

    def feedback(self, batch: TensorDict) -> None:
        """Priority updates: ``info/index`` (``-1`` = skip) with ``info/priority``."""
        self.buffer.update(batch.get(K.INFO_INDEX), priority=batch.get(K.INFO_PRIORITY))
