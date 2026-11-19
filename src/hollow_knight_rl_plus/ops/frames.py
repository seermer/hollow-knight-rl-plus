"""Frame stacking over trajectory windows (spec 01 §3)."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor


def stack_frames(
    frames: Tensor,
    is_init: Tensor,
    k: int,
    fill: Literal["repeat", "zeros"] = "repeat",
    observed: Tensor | None = None,
    stale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Stack the last ``k`` frames of each position along the first feature dim.

    ``frames``: ``[*lead, T, C, *rest]``; ``is_init``: ``[*lead, T]``. Returns
    ``(stacked [*lead, T, k*C, *rest], has_context [*lead, T])``, oldest frame first.

    Frames from before an episode start (``is_init``) are replaced per ``fill``: the
    episode's first frame (``repeat``) or zeros. ``has_context`` is false where a needed
    past frame of the same episode is not in the window or is padding (``observed`` false,
    ``[*lead, T]``), i.e. the stacked value depends on records the window does not contain, and
    where any frame used in the stack is ``stale`` (``[*lead, T]``; it does not follow its action, 02 §2.1).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    tdim = is_init.ndim - 1
    is_init = is_init.bool()
    observed = torch.ones_like(is_init) if observed is None else observed.bool()
    stale = torch.zeros_like(is_init) if stale is None else stale.bool()
    current = frames
    out = [frames]
    crossed = torch.zeros_like(is_init)  # an episode start lies in (t - i, t]
    has_context = ~stale
    for i in range(1, k):
        crossed = crossed | _shift_right(is_init, i - 1, False, tdim)
        has_context = has_context & (crossed | _shift_right(observed, i, False, tdim))
        has_context = has_context & (crossed | ~_shift_right(stale, i, False, tdim))
        earlier = _shift_right(frames, i, 0, tdim)
        replacement = current if fill == "repeat" else torch.zeros_like(current)
        sel = crossed.reshape(*crossed.shape, *([1] * (frames.ndim - is_init.ndim)))
        current = torch.where(sel, replacement, earlier)
        out.append(current)
    return torch.cat(out[::-1], dim=tdim + 1), has_context


def _shift_right(x: Tensor, i: int, fill: float | bool, dim: int) -> Tensor:
    """``out[t] = x[t - i]`` along ``dim``, with ``fill`` before the start."""
    if i == 0:
        return x
    i = min(i, x.shape[dim])  # shifted past the start: all fill
    pad_shape = list(x.shape)
    pad_shape[dim] = i
    pad = torch.full(pad_shape, fill, dtype=x.dtype, device=x.device)
    return torch.cat([pad, x.narrow(dim, 0, x.shape[dim] - i)], dim=dim)
