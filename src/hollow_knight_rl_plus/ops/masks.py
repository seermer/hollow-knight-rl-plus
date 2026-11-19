"""Legal-action masks (02 §4): the one place that turns a mask into values. Masks are applied only by the parts
that say so in their name (``MaskedGreedy``, ``MaskedCategoricalPolicy``, ``MaskedArgmax``, …); every other part
ignores ``mask/action``."""

from __future__ import annotations

from torch import Tensor


def legal_only(values: Tensor, legal: Tensor, fill: float = float("-inf")) -> Tensor:
    """``values`` with the entries ``legal`` marks false set to ``fill`` (last dim: one entry per action)."""
    if legal.shape[-1] != values.shape[-1]:
        raise ValueError(f"mask/action has {legal.shape[-1]} entries for {values.shape[-1]} actions")
    return values.masked_fill(~legal.bool(), fill)
