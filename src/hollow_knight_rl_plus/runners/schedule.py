"""Schedules: phases that state targets, not call sequences (spec 06 §4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..agent.selectors import ActionSelector
from ..core.conditions import Condition
from .collector import CollectTarget

#: Learn triggers (06 §4); which ones a driver runs is the driver's to check.
TRIGGERS = frozenset({"episode_end", "every_k_steps", "continuous", "now"})


@dataclass
class CollectSpec:
    mode: Literal["train", "eval"] = "train"
    selector: ActionSelector | None = None  # overrides the actor's default selector for this phase
    target: CollectTarget = field(default_factory=lambda: CollectTarget(episodes=1))  # per collect call
    sinks: Sequence[str] | Literal["all"] = "all"
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in ("train", "eval"):
            raise ValueError(f"unknown collect.mode {self.mode!r}; known: ['eval', 'train']")


@dataclass
class LearnSpec:
    programs: list[str] | Literal["all"] = "all"
    ratio: float | None = None  # updates per env step collected
    per_trigger: int | None = None  # or a fixed number of updates per trigger
    trigger: Literal["episode_end", "every_k_steps", "continuous", "now"] = "episode_end"
    max_wall_s: float | None = None
    when: Mapping[str, Any] | Condition | None = None  # gate checked at each trigger

    def __post_init__(self) -> None:
        if self.trigger not in TRIGGERS:
            raise ValueError(f"unknown learn.trigger {self.trigger!r}; known: {sorted(TRIGGERS)}")


@dataclass
class Phase:
    name: str
    until: Mapping[str, Any] | Condition
    collect: CollectSpec | None = None
    learn: LearnSpec | None = None
    on_enter: Sequence[str] = ()  # actions when the phase starts (06 §4): clear_buffer


Schedule = Sequence[Phase]

#: Phase entry actions the sync driver knows.
ON_ENTER = frozenset({"clear_buffer"})
