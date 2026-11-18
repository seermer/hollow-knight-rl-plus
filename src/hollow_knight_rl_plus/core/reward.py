"""Reward terms, termination rules and their combinators (spec 02 §5.2, §6).

They live in ``core`` because both envs (online) and learning steps (relabelling stored data) use them.
Terms and rules read records: ``prev`` and ``cur`` have the same batch shape ``[*B]`` and a term returns
``[*B]``, elementwise over batch dims, so one term runs online (``[1]``) and on windows (``[B, T-1]``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import torch
from tensordict import TensorDict
from torch import Tensor

from .keys import Key, NormKey, as_key, key_str


@runtime_checkable
class RewardTerm(Protocol):
    requires: tuple[NormKey, ...]  # signals/*, events/*, time/* keys
    weight: float

    def __call__(self, prev: TensorDict, cur: TensorDict) -> Tensor: ...


class RewardFn:
    """A named, weighted set of terms: ``reward = sum(weight * term)``. ``None`` entries are removed (config
    ``null``). ``parts()`` also returns each weighted term, for logging per-term contributions."""

    def __init__(self, terms: Mapping[str, RewardTerm | None]) -> None:
        self.terms = {n: t for n, t in terms.items() if t is not None}

    @property
    def requires(self) -> tuple[NormKey, ...]:
        return tuple(dict.fromkeys(k for t in self.terms.values() for k in t.requires))

    def parts(self, prev: TensorDict, cur: TensorDict) -> dict[str, Tensor]:
        out = {}
        for name, term in self.terms.items():
            value = term(prev, cur)
            if value.shape != cur.batch_size:
                raise ValueError(f"reward term {name!r} returned shape {tuple(value.shape)}, not {cur.batch_size}")
            out[name] = term.weight * value.float()
        return out

    def __call__(self, prev: TensorDict, cur: TensorDict) -> Tensor:
        parts = self.parts(prev, cur)
        total = torch.zeros(cur.batch_size)
        for v in parts.values():
            total = total + v
        return total


@dataclass(frozen=True)
class Termination:
    kind: Literal["terminated", "truncated"]
    reason: str  # "win", "death", "timeout", ...; logged in episode metadata


@runtime_checkable
class TerminationRule(Protocol):
    requires: tuple[NormKey, ...]

    def __call__(self, cur: TensorDict, t: int) -> Termination | None: ...


def first_termination(rules: Mapping[str, TerminationRule | None], cur: TensorDict, t: int) -> Termination | None:
    """The first rule (in order) that fires. ``terminated`` wins over ``truncated`` when both fire."""
    fired = [r for rule in rules.values() if rule is not None and (r := rule(cur, t)) is not None]
    for r in fired:
        if r.kind == "terminated":
            return r
    return fired[0] if fired else None


def read(td: TensorDict, key: Key) -> Tensor:
    k = as_key(key)
    value = td.get(k, None)
    if value is None:
        raise KeyError(f"record has no {key_str(k)}")
    return value
