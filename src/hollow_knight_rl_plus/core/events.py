"""Run events and hooks (spec 06 §6). The set of kinds is open; plugins prefix their own."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .counters import CounterSnapshot


@dataclass(frozen=True)
class Event:
    kind: str
    counters: CounterSnapshot
    payload: Mapping[str, Any] = field(default_factory=dict)


EventHook = Callable[[Event], None]


class EventBus:
    """Delivers events to hooks in registration order. Hooks never mutate learner state."""

    def __init__(self, hooks: Mapping[str, EventHook] | None = None) -> None:
        self.hooks: dict[str, EventHook] = dict(hooks or {})

    def emit(self, kind: str, counters: CounterSnapshot, **payload: Any) -> None:
        event = Event(kind, counters, payload)
        for hook in self.hooks.values():
            hook(event)
