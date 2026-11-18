"""Device-independent input timelines and sinks (spec 02 §3.2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal, NamedTuple, Protocol, runtime_checkable

#: Logical game inputs (snake_case on the wire); axes are ``move_x`` / ``move_y`` in [-1, 1].
LOGICAL_INPUTS = (
    "left",
    "right",
    "up",
    "down",
    "jump",
    "attack",
    "dash",
    "cast",
    "focus",
    "quick_cast",
    "super_dash",
    "dream_nail",
    "menu",
    "confirm",
    "back",
)
AXES = ("move_x", "move_y")


class InputEvent(NamedTuple):
    at: float  # seconds of game time from the start of the timeline
    input: str  # a logical input or an axis
    value: float  # 1/0 for buttons, [-1, 1] for axes


@dataclass(frozen=True)
class InputTimeline:
    """Events sorted by ``at``. A new timeline releases everything the previous one held; values set here stay
    held until the next timeline (they may extend beyond the tick)."""

    events: tuple[InputEvent, ...] = ()

    def __post_init__(self) -> None:
        known = set(LOGICAL_INPUTS) | set(AXES)
        for e in self.events:
            if e.input not in known:
                raise ValueError(f"unknown input {e.input!r}; known: {sorted(known)}")
        object.__setattr__(self, "events", tuple(sorted(self.events, key=lambda e: e.at)))

    def to_wire(self) -> list[dict]:
        return [{"at": e.at, "input": e.input, "value": e.value} for e in self.events]


@dataclass(frozen=True)
class InputCapabilities:
    background_safe: bool  # needs no focus and touches no user device
    axes: bool
    min_event_spacing_s: float
    ack: Literal["dispatch", "consume"]  # how far the sink can confirm execution (02 §2.1)
    needs: tuple[str, ...] = ()


@dataclass(frozen=True)
class InputReceipt:
    id: int
    status: Literal["pending", "dispatched", "consumed", "failed", "superseded"]
    t_dispatched: float | None = None
    t_consumed: float | None = None
    frame_index: int | None = None
    error: str | None = None

    @property
    def t_exec_start(self) -> float | None:
        return self.t_consumed if self.t_consumed is not None else self.t_dispatched


@runtime_checkable
class InputSink(Protocol):
    capabilities: InputCapabilities

    def open(self) -> None: ...
    def submit(self, timeline: InputTimeline) -> int: ...  # non-blocking; a submission id
    def receipt(self, id: int, timeout: float = 0.0) -> InputReceipt: ...
    def release_all(self) -> None: ...
    def close(self) -> None: ...


class NullSink:
    """Discards everything; acknowledges consumption at once (dry runs, tests)."""

    capabilities = InputCapabilities(background_safe=True, axes=True, min_event_spacing_s=0.0, ack="consume")

    def __init__(self) -> None:
        self._n = 0
        self.submitted: list[InputTimeline] = []

    def open(self) -> None:
        pass

    def submit(self, timeline: InputTimeline) -> int:
        self._n += 1
        self.submitted.append(timeline)
        return self._n

    def receipt(self, id: int, timeout: float = 0.0) -> InputReceipt:
        now = time.perf_counter()
        return InputReceipt(id, "consumed", now, now)

    def release_all(self) -> None:
        pass

    def close(self) -> None:
        pass
