"""Data sources: what programs sample from (spec 03 §2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from tensordict import TensorDict

from ..core import keys as K
from ..core.data import Buffer, SampleRequest
from ..core.specs import Binary, Composite, Unbounded
from .replay import ReplayBuffer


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


class RolloutSource(BufferSource):
    """On-policy rollouts (05 §4.1): every record committed since the last ``clear``, as padded episodes.

    ``snapshot`` returns ``[E, T_max]``: one row per episode piece, in trajectory order, padded at the end with
    copies of the row's last record (``mask/observed`` false, ``info/index`` -1). A piece is a run of consecutive
    records of one episode; an episode cut by a rollout boundary (``every_k_steps`` collection) appears as a piece
    that starts or ends mid-episode, and the steps reading it mask what they cannot compute there.
    """

    #: each rollout must come from the weights that learn from it (drivers that learn while collecting refuse it)
    on_policy = True

    def __init__(self, buffer: Buffer, clear_after: bool = True) -> None:
        if not isinstance(buffer, ReplayBuffer):
            raise TypeError("RolloutSource needs a ReplayBuffer (it reads records in write order)")
        super().__init__(buffer)
        self.rollout_buffer = buffer
        self.clear_after = clear_after
        self._past: TensorDict | None = None

    def __len__(self) -> int:
        return self.rollout_buffer.since_clear

    def snapshot(self) -> TensorDict:
        return self.snapshot_with_context(past=0, tail=None)

    def snapshot_with_context(self, past: int, tail: TensorDict | None) -> TensorDict:
        """Include preceding context and the pending next observation for a continued episode.

        These records are observed so steps can use them, but their storage index is -1. The past contains
        raw observations from older rollouts. The pending observation has no action yet and is never stored.
        """
        records, index = self.rollout_buffer.contents()
        if index.numel() == 0:
            return TensorDict({}, batch_size=[0, 0])
        if past:
            previous = self._past
            if previous is not None and self._consecutive(previous[-1:], records[:1]):
                previous = previous[-past:]
                records = TensorDict.cat([previous, records])
                index = torch.cat([index.new_full((len(previous),), -1), index])
            self._past = records[-past:].clone()
        if tail is not None and self._consecutive(records[-1:], tail):
            tail = tail.select(*[k for k, _ in self.rollout_buffer.spec.leaves()]).to(records.device)
            records = TensorDict.cat([records, tail])
            index = torch.cat([index, index.new_full((1,), -1)])
        n = index.numel()
        eid = records.get(K.EPISODE_ID).reshape(n).cpu()
        t = records.get(K.T).reshape(n).cpu()
        starts = torch.ones(n, dtype=torch.bool)
        starts[1:] = (eid[1:] != eid[:-1]) | (t[1:] != t[:-1] + 1)
        first = starts.nonzero().squeeze(-1)
        lengths = torch.diff(torch.cat([first, torch.tensor([n])]))
        t_max = int(lengths.max())
        offsets = torch.arange(t_max)
        observed = offsets[None, :] < lengths[:, None]
        last = first + lengths - 1
        pos = torch.where(observed, first[:, None] + offsets[None, :], last[:, None])  # [E, T_max] into records
        out = records[pos]
        out.set(K.MASK_OBSERVED, observed)
        out.set(K.INFO_INDEX, torch.where(observed, index[pos], -1))
        out.set(K.INFO_PRIORITY_WEIGHT, torch.ones(observed.shape))
        return out

    @staticmethod
    def _consecutive(previous: TensorDict, following: TensorDict) -> bool:
        return int(previous.get(K.EPISODE_ID).item()) == int(following.get(K.EPISODE_ID).item()) and (
            int(previous.get(K.T).item()) + 1 == int(following.get(K.T).item())
        )

    def clear(self) -> None:
        self.rollout_buffer.clear()
