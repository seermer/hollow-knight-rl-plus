"""Return and bootstrap math over trajectory windows (spec 01 §4.1-4.2).

All tensors are ``[..., T]`` with the time dimension last. Alignment: ``reward[j]``,
``terminated[j]`` and ``truncated[j]`` arrived with observation ``j``, i.e. they are
the result of the action taken at ``j - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Bootstrap:
    reward: Tensor  # float [..., T]: sum_{i=1..m} (prod_{l=1..i-1} gamma[t+l]) * reward[t+i]
    discount: Tensor  # float [..., T]: factor on the value of obs[t + offset]; 0 after termination
    offset: Tensor  # int64 [..., T]: m, distance to the bootstrap observation
    mask: Tensor  # bool  [..., T]: the position yields a usable transition target


def nstep_bootstrap(
    reward: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    n: int,
    gamma: float | Tensor,
    *,
    valid: Tensor | None = None,
    valid_action: Tensor | None = None,
    observed: Tensor | None = None,
    is_init: Tensor | None = None,
    stale: Tensor | None = None,
) -> Bootstrap:
    """n-step bootstrap quantities for every position of a window (01 §4.2 table).

    ``gamma`` is a float or a tensor broadcastable to ``[..., T]`` whose entry ``j`` is
    the discount of the transition into record ``j`` (per-step discounts, e.g. from time gaps).

    A position ``t`` is usable (``mask``) when a transition starts there (valid record with a
    real action) and either the horizon closes inside the window at an episode end or ``n``
    future records are present. It is unusable when the return would cross an invalid or
    missing record, a new episode (``is_init``), or an invalid final record of a truncation. A ``stale``
    observation (02 §2.1) at ``t`` or within the horizon counts like invalid data.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    shape, device = reward.shape, reward.device

    def flag(x: Tensor | None, default: bool) -> Tensor:
        return torch.full(shape, default, dtype=torch.bool, device=device) if x is None else x.bool()

    terminated, truncated = terminated.bool(), truncated.bool()
    valid, valid_action = flag(valid, True), flag(valid_action, True)
    observed, is_init, stale = flag(observed, True), flag(is_init, False), flag(stale, False)
    valid = valid & ~stale
    gamma_t = torch.as_tensor(gamma, dtype=reward.dtype, device=device).expand(shape)

    ok0 = valid & valid_action & observed

    def ahead(x: Tensor, fill: float | bool) -> Tensor:
        """``out[..., t, k-1] = x[..., t + k]`` for ``k = 1..n``, ``fill`` past the end."""
        pad = torch.full((*x.shape[:-1], n), fill, dtype=x.dtype, device=x.device)
        return torch.cat([x[..., 1:], pad], dim=-1).unfold(-1, n, 1)[..., : x.shape[-1], :]

    present = ahead(observed, False) & ~ahead(is_init, True)
    blocked = ~present | ~ahead(valid, True)  # reaching such a record makes the target unusable
    ends = ahead(terminated, False) | ahead(truncated, False)
    # a step k is reached if no earlier step blocked or ended the horizon
    stops = (blocked | ends).to(torch.int32)
    reached = (stops.cumsum(-1) - stops) == 0
    ok = ok0 & ~(reached & blocked).any(-1)
    step = reached & ~blocked & ok[..., None]  # contiguous prefix of contributing steps
    gammas = torch.where(step, ahead(gamma_t, 1.0), torch.ones_like(gamma_t[..., None]))
    disc_incl = gammas.cumprod(-1)
    disc_excl = torch.cat([torch.ones_like(disc_incl[..., :1]), disc_incl[..., :-1]], dim=-1)
    acc = (step * disc_excl * ahead(reward, 0.0)).sum(-1)
    offset = step.sum(-1)
    disc = disc_incl[..., -1]  # product over the contributing steps (others are 1)
    terminal = (step & ahead(terminated, False)).any(-1)
    discount = torch.where(terminal, torch.zeros_like(disc), disc)
    zero = torch.zeros_like(reward)
    return Bootstrap(
        reward=torch.where(ok, acc, zero),
        discount=torch.where(ok, discount, zero),
        offset=torch.where(ok, offset, torch.zeros_like(offset)),
        mask=ok,
    )


def gather_time(x: Tensor, offset: Tensor) -> Tensor:
    """``out[..., t, *f] = x[..., t + offset[..., t], *f]`` for ``x`` of shape ``offset.shape + f``.

    Indices past the end are clamped; callers mask those positions.
    """
    T = offset.shape[-1]
    idx = (torch.arange(T, device=offset.device) + offset).clamp(max=T - 1)
    feat = x.shape[offset.ndim :]
    idx = idx.reshape(*idx.shape, *([1] * len(feat))).expand(*idx.shape, *feat)
    return x.gather(offset.ndim - 1, idx)


@dataclass
class Advantages:
    advantage: Tensor  # float [..., T]; 0 where not ``mask``
    ret: Tensor  # float [..., T]: advantage + value, the value target
    mask: Tensor  # bool [..., T]: the position has an advantage


def gae(
    value: Tensor,
    reward: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    gamma: float,
    lam: float,
    *,
    valid: Tensor | None = None,
    valid_action: Tensor | None = None,
    observed: Tensor | None = None,
    is_init: Tensor | None = None,
    stale: Tensor | None = None,
) -> Advantages:
    """Generalised advantage estimation (Schulman et al. 2016) over windows, with the record alignment above.

    Position ``t`` has an advantage when a transition starts there (valid, observed record with a real action)
    and its next record is in the window, of the same episode and valid. ``δ_t = r[t+1] + γ V(t+1) - V(t)``, with
    no bootstrap if ``terminated[t+1]``; a truncated episode bootstraps from its final record's value. The λ-sum
    continues into ``t + 1`` only while ``t + 1`` has an advantage itself, so a cut (window end, invalid or stale
    record, episode end) truncates it there, bootstrapping from ``V`` as at a rollout end.
    """
    shape, device = value.shape, value.device

    def flag(x: Tensor | None, default: bool) -> Tensor:
        return torch.full(shape, default, dtype=torch.bool, device=device) if x is None else x.bool()

    def nxt(x: Tensor, fill: float | bool) -> Tensor:
        pad = torch.full((*x.shape[:-1], 1), fill, dtype=x.dtype, device=x.device)
        return torch.cat([x[..., 1:], pad], dim=-1)

    valid, valid_action = flag(valid, True), flag(valid_action, True)
    observed, is_init, stale = flag(observed, True), flag(is_init, False), flag(stale, False)
    usable = valid & ~stale & observed
    mask = usable & valid_action & nxt(usable, False) & ~nxt(is_init, True)
    term1 = nxt(terminated.bool(), False)
    ends = term1 | nxt(truncated.bool(), False)
    delta = nxt(reward.float(), 0.0) + gamma * nxt(value, 0.0) * (~term1) - value
    cont = mask & ~ends & nxt(mask, False)
    adv = torch.zeros_like(value)
    running = torch.zeros_like(value[..., 0])
    for t in range(shape[-1] - 1, -1, -1):
        running = delta[..., t] + gamma * lam * cont[..., t] * running
        adv[..., t] = running
    adv = torch.where(mask, adv, torch.zeros_like(adv))
    return Advantages(advantage=adv, ret=torch.where(mask, adv + value, torch.zeros_like(adv)), mask=mask)
