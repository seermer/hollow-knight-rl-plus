"""Distributional RL math."""

from __future__ import annotations

import torch
from torch import Tensor


def project_categorical(probs: Tensor, support: Tensor, reward: Tensor, discount: Tensor) -> Tensor:
    """Project ``reward + discount * Z`` onto a fixed, evenly spaced ``support`` (C51).

    ``probs``: ``[..., A]`` distribution over ``support`` (``[A]``); ``reward`` and
    ``discount`` broadcast to ``probs.shape[:-1]``. Returns ``[..., A]``.
    """
    atoms = support.numel()
    if atoms < 2:
        raise ValueError("support needs at least two atoms")
    v_min, v_max = support[0].item(), support[-1].item()
    delta = (v_max - v_min) / (atoms - 1)
    lead = probs.shape[:-1]
    tz = (reward.expand(lead).unsqueeze(-1) + discount.expand(lead).unsqueeze(-1) * support).clamp(v_min, v_max)
    b = ((tz - v_min) / delta).clamp(0, atoms - 1)  # rounding at v_max may exceed atoms - 1 otherwise
    lower, upper = b.floor().long(), b.ceil().long()
    # when b lands exactly on an atom, lower == upper and both weights below would be 0
    lower = torch.where((upper > 0) & (lower == upper), lower - 1, lower)
    upper = torch.where((lower < atoms - 1) & (lower == upper), upper + 1, upper)
    out = torch.zeros_like(probs)
    out.scatter_add_(-1, lower, probs * (upper.to(b.dtype) - b))
    out.scatter_add_(-1, upper, probs * (b - lower.to(b.dtype)))
    return out
