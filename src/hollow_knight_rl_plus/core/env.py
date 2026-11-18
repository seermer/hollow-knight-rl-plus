"""Env and sink contracts the collector depends on (spec 02 §1, 03 §3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from tensordict import TensorDict

from .specs import Composite


@dataclass
class EnvHealth:
    ok: bool = True
    reason: str = ""
    invalid_from_t: int | None = None  # watchdog: invalidate [invalid_from_t, end] (01 §4.4)


@runtime_checkable
class EnvAdapter(Protocol):
    """Emits step records aligned per 01 §4.1. Constructors do no I/O; ``open()`` acquires resources."""

    record_spec: Composite  # everything a record may contain (env-written keys)
    action_spec: Composite  # fields of action/*
    can_park: bool  # can idle for an unbounded time between episodes without consequences (02 §2.2)

    def open(self) -> None: ...
    def reset(self) -> TensorDict: ...  # first record of an episode, batch [1], is_init = True
    def step(self, action: TensorDict) -> TensorDict: ...  # next record, batch [1]
    def park(self) -> None: ...
    def health(self) -> EnvHealth: ...
    def close(self) -> None: ...

    # Optional: ``episode_info() -> dict[str, float]`` is merged into ``EpisodeSummary.extra`` at episode end;
    # ``set_mode("train" | "eval")`` is called with the actor's mode and takes effect at the next reset.


@dataclass
class EpisodeSummary:
    episode_id: int
    length: int  # decisions taken (records - 1)
    return_: float  # sum of rewards
    terminated: bool
    truncated: bool
    valid: bool = True
    invalid_from_t: int | None = None
    tags: tuple[str, ...] = ()
    extra: dict = field(default_factory=dict)


@runtime_checkable
class StepSink(Protocol):
    def write(self, record: TensorDict) -> None: ...
    def end_episode(self, summary: EpisodeSummary) -> None: ...
    def invalidate(self, episode_id: int, t_from: int) -> None: ...  # retroactive (01 §4.4, 03 §3.1)
    def flush(self) -> None: ...
    def close(self) -> None: ...
