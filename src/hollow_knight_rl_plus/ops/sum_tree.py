"""A batched sum tree for weighted sampling (prioritized replay)."""

from __future__ import annotations

import torch
from torch import Tensor


class SumTree:
    """Non-negative weights over ``capacity`` slots; O(log N) batched update and search.

    Weights are float64 so long-running sums do not drift. Slots with weight 0 are never sampled.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._size = 1 << (capacity - 1).bit_length()
        self._depth = self._size.bit_length() - 1  # levels between the root and the leaves
        self.tree = torch.zeros(2 * self._size, dtype=torch.float64)

    def total(self) -> float:
        return float(self.tree[1])

    def get(self, index: Tensor) -> Tensor:
        return self.tree[self._size + index.long()]

    def set(self, index: Tensor, weight: Tensor) -> None:
        """Set weights. For a slot listed more than once, the last value wins."""
        index = index.long().reshape(-1)
        weight = torch.as_tensor(weight, dtype=torch.float64).expand(index.shape).reshape(-1)
        if index.numel() == 0:
            return
        if index.numel() == 1:  # one record per step (step commits): plain floats, no tensor ops per level
            self._set_one(int(index[0]), float(weight[0]))
            return
        if (index < 0).any() or (index >= self.capacity).any():
            raise IndexError("sum tree index out of range")
        if (weight < 0).any() or not torch.isfinite(weight).all():
            raise ValueError("weights must be finite and non-negative")
        # keep the last occurrence of each slot
        slots, inverse = torch.unique(index, return_inverse=True)
        order = torch.arange(index.numel())
        last = torch.full(slots.shape, -1, dtype=torch.long).scatter_reduce(0, inverse, order, "amax")
        node = slots + self._size
        self.tree[node] = weight[last]
        # Parents may repeat; every write of a repeated parent stores the same sum, so no dedup is needed.
        for _ in range(self._depth):
            node = node // 2
            self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]

    def _set_one(self, slot: int, w: float) -> None:
        if not 0 <= slot < self.capacity:
            raise IndexError("sum tree index out of range")
        if not (w >= 0 and w != float("inf")):
            raise ValueError("weights must be finite and non-negative")
        t = self.tree.numpy()  # shares memory with the tensor
        node = slot + self._size
        t[node] = w
        while node > 1:
            node //= 2
            t[node] = t[2 * node] + t[2 * node + 1]

    def find(self, mass: Tensor) -> Tensor:
        """Slots whose cumulative-weight interval contains each ``mass`` in ``[0, total)``."""
        mass = mass.to(torch.float64).clone()
        node = torch.ones(mass.shape, dtype=torch.long)
        for _ in range(self._depth):
            left = self.tree[2 * node]
            go_right = (mass >= left) & (self.tree[2 * node + 1] > 0)  # never step into an empty subtree
            mass = torch.where(go_right, mass - left, mass)
            node = 2 * node + go_right.long()
        return node - self._size

    def sample(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """``n`` slots drawn proportionally to weight, stratified over ``n`` equal mass segments."""
        total = self.total()
        if total <= 0:
            raise ValueError("cannot sample: all weights are zero")
        u = torch.rand(n, generator=generator, dtype=torch.float64)
        mass = (torch.arange(n, dtype=torch.float64) + u) * (total / n)
        return self.find(mass.clamp(max=total * (1 - 1e-12)))

    def clear(self) -> None:
        self.tree.zero_()
