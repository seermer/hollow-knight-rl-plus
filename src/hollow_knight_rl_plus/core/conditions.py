"""Counter and metric conditions (spec 06 §8): phase ends, learn gates, ``_enabled_when_``.

Config forms: ``{env_steps: N}`` (≥), ``{updates: N}`` (all programs), ``{updates.main: N}``, ``{since_update.main: N}``, ``{episodes: N}``,
``{wall_s: S}``, ``{phase.env_steps: N}`` / ``{phase.episodes: N}`` (since the phase started), ``{metric: name, gte|gt|lte|lt: x}``, ``{all: [...]}``, ``{any: [...]}``, ``{not: c}``.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping
from typing import Any

from .counters import CounterSnapshot

Condition = Callable[[CounterSnapshot, Mapping[str, float]], bool]

_COMPARE = {"gte": operator.ge, "gt": operator.gt, "lte": operator.le, "lt": operator.lt}


def counter_value(counters: CounterSnapshot, name: str) -> float:
    """The value of a counter by its config name (``env_steps``, ``updates``, ``updates.main``, …)."""
    if name in ("phase.env_steps", "phase.episodes"):
        return float(getattr(counters, name.replace(".", "_")))
    if "." in name:
        group, program = name.split(".", 1)
        if group not in ("updates", "since_update"):
            raise ValueError(f"unknown counter {name!r}")
        return float(getattr(counters, group).get(program, 0))
    if name == "updates":  # every program's updates together: what shared configs count (09 §5)
        return float(sum(counters.updates.values()))
    if name not in ("env_steps", "episodes", "wall_s", "phase_index"):
        raise ValueError(f"unknown counter {name!r}")
    return float(getattr(counters, name))


def condition(spec: Mapping[str, Any] | Condition | None) -> Condition:
    """Build a condition from its config form (``None`` = never true)."""
    if spec is None:
        return lambda c, m: False
    if callable(spec):
        return spec
    spec = dict(spec)
    if "all" in spec:
        parts = [condition(s) for s in spec["all"]]
        return lambda c, m: all(p(c, m) for p in parts)
    if "any" in spec:
        parts = [condition(s) for s in spec["any"]]
        return lambda c, m: any(p(c, m) for p in parts)
    if "not" in spec:
        inner = condition(spec["not"])
        return lambda c, m: not inner(c, m)
    if "metric" in spec:
        name = spec.pop("metric")
        if len(spec) != 1 or next(iter(spec)) not in _COMPARE:
            raise ValueError(f"metric condition needs exactly one of {sorted(_COMPARE)}")
        op_name, threshold = next(iter(spec.items()))
        op = _COMPARE[op_name]
        return lambda c, m: name in m and op(m[name], threshold)
    if len(spec) != 1:
        raise ValueError(f"a counter condition has exactly one counter, got {sorted(spec)}")
    name, threshold = next(iter(spec.items()))
    counter_value(CounterSnapshot(), name)  # validate the name now
    return lambda c, m: counter_value(c, name) >= float(threshold)
