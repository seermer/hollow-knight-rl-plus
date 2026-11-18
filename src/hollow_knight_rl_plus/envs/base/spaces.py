"""Gymnasium space ⇄ framework spec converters (spec 01 §2: converters live at the boundary)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from ...core.specs import Binary, Bounded, Categorical, Composite, Leaf, MultiCategorical, Spec, Unbounded


def _dtype(np_dtype: np.dtype) -> torch.dtype:
    return torch.from_numpy(np.zeros((), dtype=np_dtype)).dtype


def from_gymnasium(space: gym.Space) -> Spec:
    """A framework spec for a Gymnasium space (Box, Discrete, MultiDiscrete, MultiBinary, Dict)."""
    if isinstance(space, gym.spaces.Discrete):
        if int(space.start) != 0:
            raise ValueError("Discrete spaces with start != 0 are not supported")
        return Categorical(int(space.n))
    if isinstance(space, gym.spaces.MultiDiscrete):
        return MultiCategorical(tuple(int(n) for n in np.asarray(space.nvec).reshape(-1)))
    if isinstance(space, gym.spaces.MultiBinary):
        return Binary(tuple(np.atleast_1d(space.n).tolist()))
    if isinstance(space, gym.spaces.Box):
        dtype = _dtype(space.dtype)
        low, high = np.asarray(space.low), np.asarray(space.high)
        if np.isfinite(low).all() and np.isfinite(high).all() and dtype.is_floating_point:
            return Bounded(
                space.shape,
                torch.from_numpy(low.astype(np.float64)),
                torch.from_numpy(high.astype(np.float64)),
                dtype=dtype,
            )
        return Unbounded(space.shape, dtype)
    if isinstance(space, gym.spaces.Dict):
        return Composite({k: from_gymnasium(v) for k, v in space.spaces.items()})
    raise TypeError(f"unsupported Gymnasium space {space!r}")


def to_gymnasium(spec: Spec) -> gym.Space:
    """The inverse for the classes that have a Gymnasium counterpart."""
    if isinstance(spec, Composite):
        return gym.spaces.Dict({n: to_gymnasium(s) for n, s in spec.children().items()})
    assert isinstance(spec, Leaf)
    if isinstance(spec, Categorical) and not spec.shape:
        return gym.spaces.Discrete(spec.n)
    if isinstance(spec, MultiCategorical):
        return gym.spaces.MultiDiscrete(list(spec.nvec))
    if isinstance(spec, Binary):
        return gym.spaces.MultiBinary(list(spec.shape) or 1)
    np_dtype = torch.zeros((), dtype=spec.dtype).numpy().dtype
    if isinstance(spec, Bounded):
        low, high = spec.bounds()
        return gym.spaces.Box(low.numpy().astype(np_dtype), high.numpy().astype(np_dtype), dtype=np_dtype)
    if isinstance(spec, Unbounded):
        if np.issubdtype(np_dtype, np.integer):
            info = np.iinfo(np_dtype)
            return gym.spaces.Box(info.min, info.max, tuple(spec.shape), dtype=np_dtype)
        return gym.spaces.Box(-np.inf, np.inf, tuple(spec.shape), dtype=np_dtype)
    raise TypeError(f"no Gymnasium counterpart for {spec!r}")
