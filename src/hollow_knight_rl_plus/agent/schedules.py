"""Scalar schedules over counters (spec 04 §3): ε decay, PER β, coefficients, learning rates."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Protocol

from ..core.counters import CounterSnapshot


class ScalarSchedule(Protocol):
    def __call__(self, counters: CounterSnapshot) -> float: ...


def _counter(counters: CounterSnapshot, name: str) -> float:
    """``env_steps``, ``episodes``, ``wall_s`` or ``updates.<program>``."""
    if name.startswith("updates."):
        return float(counters.updates.get(name.split(".", 1)[1], 0))
    return float(getattr(counters, name))


class Constant:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self, counters: CounterSnapshot) -> float:
        return self.value


class Linear:
    """``start`` → ``end`` over ``steps`` units of ``counter``, after ``delay``; constant afterwards."""

    def __init__(self, start: float, end: float, steps: float, counter: str = "env_steps", delay: float = 0) -> None:
        if steps <= 0:
            raise ValueError("steps must be > 0")
        self.start, self.end, self.steps, self.counter, self.delay = start, end, steps, counter, delay

    def __call__(self, counters: CounterSnapshot) -> float:
        frac = min(max((_counter(counters, self.counter) - self.delay) / self.steps, 0.0), 1.0)
        return self.start + frac * (self.end - self.start)


class Exponential:
    """``start * rate ** (x / steps)``, clamped at ``floor``."""

    def __init__(self, start: float, rate: float, steps: float, floor: float = 0.0, counter: str = "env_steps") -> None:
        self.start, self.rate, self.steps, self.floor, self.counter = start, rate, steps, floor, counter

    def __call__(self, counters: CounterSnapshot) -> float:
        return max(self.floor, self.start * self.rate ** (_counter(counters, self.counter) / self.steps))


class Cosine:
    def __init__(self, start: float, end: float, steps: float, counter: str = "env_steps") -> None:
        self.start, self.end, self.steps, self.counter = start, end, steps, counter

    def __call__(self, counters: CounterSnapshot) -> float:
        frac = min(_counter(counters, self.counter) / self.steps, 1.0)
        return self.end + 0.5 * (self.start - self.end) * (1 + math.cos(math.pi * frac))


class Piecewise:
    """Linear interpolation through ``points = [(x, value), ...]`` (x ascending); constant outside."""

    def __init__(self, points: Sequence[tuple[float, float]], counter: str = "env_steps") -> None:
        pts = sorted((float(x), float(v)) for x, v in points)
        if not pts:
            raise ValueError("need at least one point")
        self.points, self.counter = pts, counter

    def __call__(self, counters: CounterSnapshot) -> float:
        x = _counter(counters, self.counter)
        pts = self.points
        if x <= pts[0][0]:
            return pts[0][1]
        for (x0, v0), (x1, v1) in itertools.pairwise(pts):
            if x <= x1:
                return v0 + (x - x0) / (x1 - x0) * (v1 - v0)
        return pts[-1][1]


def as_schedule(value: float | ScalarSchedule) -> ScalarSchedule:
    return Constant(float(value)) if isinstance(value, (int, float)) else value
