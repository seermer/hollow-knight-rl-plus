"""Window replay over a torchrl storage (spec 03 §1).

Records are stored once per step, flat and trajectory-ordered, in a ring. A sample is a
batch of ``[B, T]`` windows anchored at a record (the window's first trained position);
the window spans ``past`` records before and ``L - 1 + future`` after it.

Window element ``d`` is a real record (``mask/observed``) only if it belongs to the
anchor's episode at ``t_anchor + d``. That one rule handles episode boundaries on both
sides, unwritten storage and records overwritten by the ring; other elements are padding
(a copy of the anchor record) that steps must mask, as 01 §4.2-4.3 require.

Why not torchrl's slice samplers: they prioritise a slice by its *start* record, cannot
start a slice before an episode, and never sample positions within ``T`` of an episode's
end, which with n-step targets are its terminal transitions. Storage is still torchrl's.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch
from tensordict import TensorDict
from torch import Tensor
from torchrl.data import LazyMemmapStorage, LazyTensorStorage
from torchrl.data.replay_buffers.storages import Storage

from ..core import keys as K
from ..core.counters import CounterSnapshot
from ..core.data import SampleRequest
from ..core.specs import Composite, Leaf
from ..ops.sum_tree import SumTree


class AnchorSampler:
    """Chooses anchor records: uniformly, or by priority (PER, Schaul et al. 2016).

    Only *eligible* records are ever anchors: ``valid``, with a real action
    (``mask/valid_action``), and not stale (``time/stale``). With ``prioritized=False`` every
    eligible record has weight 1 and importance weights are 1.
    """

    def __init__(
        self,
        prioritized: bool = False,
        alpha: float = 0.5,
        beta: float | Callable[[CounterSnapshot], float] = 0.4,
        eps: float = 1e-6,
    ) -> None:
        """``beta`` is a constant or a schedule over counters (e.g. ``Linear`` 0.4 → 1, 04 §3)."""
        self.prioritized, self.alpha, self.beta, self.eps = prioritized, alpha, beta, eps

    def beta_at(self, counters: CounterSnapshot | None) -> float:
        if callable(self.beta):
            return float(self.beta(counters if counters is not None else CounterSnapshot()))
        return float(self.beta)

    def bind(self, capacity: int) -> None:
        self._capacity = capacity
        self.tree = SumTree(capacity)
        self.priority = torch.zeros(capacity, dtype=torch.float64)  # raw |td| + eps
        self.eligible = torch.zeros(capacity, dtype=torch.bool)
        self.max_priority = 1.0

    def _push(self, index: Tensor) -> None:
        w = self.priority[index] ** self.alpha if self.prioritized else torch.ones(index.shape, dtype=torch.float64)
        self.tree.set(index, torch.where(self.eligible[index], w, 0.0))

    def on_extend(self, index: Tensor, eligible: Tensor) -> None:
        """New records start at the maximum priority seen so far."""
        self.priority[index] = self.max_priority
        self.eligible[index] = eligible
        self._push(index)

    def set_eligible(self, index: Tensor, eligible: Tensor) -> None:
        self.eligible[index] = eligible
        self._push(index)

    def update_priority(self, index: Tensor, priority: Tensor) -> None:
        p = priority.detach().to("cpu", torch.float64).abs() + self.eps
        self.priority[index] = p
        self.max_priority = max(self.max_priority, float(p.max()))
        self._push(index)

    def num_eligible(self) -> int:
        return int(self.eligible.sum())

    def sample(
        self, n: int, generator: torch.Generator | None, counters: CounterSnapshot | None = None
    ) -> tuple[Tensor, Tensor]:
        """``n`` anchors and their importance weights (normalised by the batch maximum)."""
        if self.tree.total() <= 0:
            raise RuntimeError("no eligible anchor records to sample from")
        anchors = self.tree.sample(n, generator)
        if not self.prioritized:
            return anchors, torch.ones(n, dtype=torch.float32)
        # (N·P(i))^-β / max: N and the total priority are the same for the whole batch and cancel
        w = self.tree.get(anchors) ** (-self.beta_at(counters))
        return anchors, (w / w.max()).to(torch.float32)

    def clear(self) -> None:
        self.bind(self._capacity)

    def state_dict(self) -> dict:
        return {"priority": self.priority.clone(), "eligible": self.eligible.clone(), "max_priority": self.max_priority}

    def load_state_dict(self, sd: dict) -> None:
        self.priority.copy_(sd["priority"])
        self.eligible.copy_(sd["eligible"])
        self.max_priority = sd["max_priority"]
        self._push(torch.arange(self._capacity))


def anchor_eligible(records: TensorDict) -> Tensor:
    """Which records may anchor a trained position (03 §1, 01 §4.3-4.4)."""
    ok = records.get(K.VALID).bool().clone()
    for key, want in ((K.MASK_VALID_ACTION, True), (K.TIME_STALE, False)):
        v = records.get(key, None)
        if v is not None:
            ok &= v.bool() == want
    return ok


class ReplayBuffer:
    """The ``Buffer`` implementation: ring writer, torchrl storage, anchor sampler."""

    def __init__(
        self,
        spec: Composite,
        capacity: int = 100_000,
        storage: Storage | Literal["memory", "memmap"] = "memory",
        sampler: AnchorSampler | None = None,
        seed: int | None = None,
    ) -> None:
        missing = [K.key_str(k) for k in (K.EPISODE_ID, K.T, K.VALID) if k not in spec]
        if missing:
            raise ValueError(f"record spec lacks {missing}, which replay needs to build windows")
        self.spec = spec
        self.capacity = capacity
        if storage == "memory":
            storage = LazyTensorStorage(capacity)
        elif storage == "memmap":
            storage = LazyMemmapStorage(capacity)
        elif isinstance(storage, str):
            raise ValueError(f"unknown storage {storage!r}; use 'memory', 'memmap' or a torchrl Storage")
        self.storage = storage
        if self.storage.max_size != capacity:
            raise ValueError(f"storage max_size {self.storage.max_size} != capacity {capacity}")
        self.sampler = sampler if sampler is not None else AnchorSampler()
        self.sampler.bind(capacity)
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)
        self._reset_index()

    def _reset_index(self) -> None:
        self._cursor = 0
        self._size = 0
        self._since_clear = 0  # records written since the last clear (rollouts, 05 §4.1)
        # record identity per slot, kept outside the storage so window checks never touch it
        self._episode = torch.full((self.capacity,), -1, dtype=torch.int64)
        self._t = torch.zeros(self.capacity, dtype=torch.int64)

    def __len__(self) -> int:
        return self._size

    def extend(self, records: TensorDict) -> Tensor:
        if records.batch_dims != 1:
            raise ValueError(f"extend takes flat [N] records, got batch_size {tuple(records.batch_size)}")
        n = records.batch_size[0]
        if n > self.capacity:
            raise ValueError(f"cannot extend {n} records into capacity {self.capacity}")
        index = (self._cursor + torch.arange(n)) % self.capacity
        self._set(index, records)
        self._episode[index] = records.get(K.EPISODE_ID).reshape(n).to("cpu", torch.int64)
        self._t[index] = records.get(K.T).reshape(n).to("cpu", torch.int64)
        self.sampler.on_extend(index, anchor_eligible(records).reshape(n).cpu())
        self._cursor = (self._cursor + n) % self.capacity
        self._size = min(self._size + n, self.capacity)
        self._since_clear += n
        return index

    @property
    def since_clear(self) -> int:
        return self._since_clear

    def contents(self) -> tuple[TensorDict, Tensor]:
        """Every record written since the last ``clear``, in write order, with its storage index.

        Fails if the ring has overwritten some of them: an on-policy rollout must fit in the buffer.
        """
        n = self._since_clear
        if n > self.capacity:
            raise RuntimeError(
                f"{n} records were written since the last clear, more than the capacity {self.capacity}; "
                "raise buffer.capacity to hold a whole rollout"
            )
        index = (self._cursor - n + torch.arange(n)) % self.capacity
        return self._get(index), index

    def sample(self, request: SampleRequest) -> TensorDict:
        b, past = request.batch_size, request.past
        anchors, weights = self.sampler.sample(b, self.generator, request.counters)
        offsets = torch.arange(request.window) - past
        index = (anchors[:, None] + offsets) % self.capacity
        observed = (self._episode[index] == self._episode[anchors, None]) & (
            self._t[index] == self._t[anchors, None] + offsets
        )
        safe = torch.where(observed, index, anchors[:, None])
        batch = self._get(safe)
        if request.keys is not None:
            batch = batch.select(*K.as_keys(request.keys))
        batch.set(K.MASK_OBSERVED, observed)
        batch.set(K.INFO_INDEX, torch.where(observed, index, -1))
        batch.set(K.INFO_PRIORITY_WEIGHT, weights[:, None].expand(b, request.window).clone())
        return batch.to(request.device) if request.device is not None else batch

    def update(self, index: Tensor, **fields: Tensor) -> None:
        """``priority=`` updates the sampler; any other field rewrites that top-level record leaf.

        ``index`` and every field share leading dims (e.g. ``[B, T]`` from ``info/index``).
        Entries with ``index < 0`` (padding) are ignored.
        """
        lead = index.ndim
        flat = index.reshape(-1).cpu()
        keep = flat >= 0
        index = flat[keep]
        values = {name: v.reshape(-1, *v.shape[lead:])[keep.to(v.device)] for name, v in fields.items()}
        if index.numel() == 0:
            return
        priority = values.pop("priority", None)
        if values:
            for name in values:
                if not isinstance(self.spec.get(name), Leaf):
                    raise KeyError(f"update: {name!r} is not a top-level record leaf")
            records = self._get(index)
            for name, v in values.items():
                old = records.get(name)
                records.set(name, v.to(old.device, old.dtype))
            self._set(index, records)
            self.sampler.set_eligible(index, anchor_eligible(records).cpu())
        if priority is not None:
            self.sampler.update_priority(index, priority)

    # torchrl annotates Storage.get/set with int/slice cursors; tensor indices are supported at runtime
    def _get(self, index: Tensor) -> TensorDict:
        return self.storage.get(index)  # pyright: ignore[reportArgumentType, reportReturnType]

    def _set(self, index: Tensor, records: TensorDict) -> None:
        self.storage.set(index, records)  # pyright: ignore[reportArgumentType]

    def clear(self) -> None:
        """Forget all records. Storage contents become unreachable and are overwritten later."""
        self._reset_index()
        self.sampler.clear()

    def state_dict(self) -> dict:
        return {
            "cursor": self._cursor,
            "size": self._size,
            "since_clear": self._since_clear,
            "episode": self._episode.clone(),
            "t": self._t.clone(),
            "sampler": self.sampler.state_dict(),
            "storage": self.storage.state_dict(),
            "generator": self.generator.get_state(),
        }

    def load_state_dict(self, sd: dict) -> None:
        self._cursor, self._size = sd["cursor"], sd["size"]
        self._since_clear = sd["since_clear"]
        self._episode.copy_(sd["episode"])
        self._t.copy_(sd["t"])
        self.storage.load_state_dict(sd["storage"])
        self.sampler.load_state_dict(sd["sampler"])
        self.generator.set_state(sd["generator"])
