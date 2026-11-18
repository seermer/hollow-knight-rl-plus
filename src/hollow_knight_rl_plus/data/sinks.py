"""Step sinks: where the collector's records go (spec 03 §3)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Literal

import torch
from tensordict import TensorDict

from ..core import keys as K
from ..core.data import Buffer
from ..core.env import EpisodeSummary


class BufferSink:
    """Writes records into a ``Buffer`` (03 §3.1).

    ``commit="episode"`` stages an episode and appends it at ``end_episode``; an invalidated tail is
    dropped first, and an episode invalid from its start never enters replay. ``commit="step"``
    appends at once and invalidates retroactively through ``Buffer.update(index, valid=False)``.
    """

    def __init__(self, buffer: Buffer, commit: Literal["episode", "step"] = "episode", remember: int = 8) -> None:
        if commit not in ("episode", "step"):
            raise ValueError(f"unknown commit mode {commit!r}")
        self.buffer, self.commit = buffer, commit
        self._keys = [k for k, _ in buffer.spec.leaves()]  # what the buffer stores (it may exclude e.g. extra/*)
        self._staged: dict[int, list[TensorDict]] = {}
        self._invalid_from: dict[int, int] = {}
        self._indices: OrderedDict[int, list[torch.Tensor]] = OrderedDict()  # step mode: recent episodes
        self._remember = remember

    def write(self, record: TensorDict) -> None:
        if len(self._keys) != len(record.keys(include_nested=True, leaves_only=True)):
            record = record.select(*self._keys)
        eid = int(record.get(K.EPISODE_ID).reshape(-1)[0])
        if self.commit == "episode":
            self._staged.setdefault(eid, []).append(record)
            return
        index = self.buffer.extend(record.reshape(-1))
        self._indices.setdefault(eid, []).append(index)
        self._indices.move_to_end(eid)
        while len(self._indices) > self._remember:
            self._indices.popitem(last=False)

    def invalidate(self, episode_id: int, t_from: int) -> None:
        if self.commit == "episode":
            self._invalid_from[episode_id] = min(t_from, self._invalid_from.get(episode_id, t_from))
            return
        chunks = self._indices.get(episode_id)
        if not chunks:
            return  # too old to reach; the collector counts updates already made (03 §3.1)
        index = torch.cat(chunks)
        tail = index[t_from:] if t_from < index.numel() else index[:0]
        if tail.numel():
            self.buffer.update(tail, valid=torch.zeros(tail.numel(), dtype=torch.bool))

    def end_episode(self, summary: EpisodeSummary) -> None:
        if self.commit != "episode":
            return
        records = self._staged.pop(summary.episode_id, [])
        cut = self._invalid_from.pop(summary.episode_id, None)
        if summary.invalid_from_t is not None:
            cut = summary.invalid_from_t if cut is None else min(cut, summary.invalid_from_t)
        if cut is not None:
            records = records[:cut]
        if records:
            self.buffer.extend(TensorDict.cat(records))

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self._staged.clear()
