"""Run counters shared by collector, learner and schedules (spec 06 §8)."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class CounterSnapshot:
    """Immutable view of the counters; what steps, schedules and conditions read."""

    env_steps: int = 0
    episodes: int = 0
    updates: Mapping[str, int] = field(default_factory=dict)
    since_update: Mapping[str, int] = field(default_factory=dict)
    phase: str = ""
    phase_index: int = 0
    wall_s: float = 0.0
    phase_env_steps: int = 0  # since the current phase started
    phase_episodes: int = 0


class Counters:
    """Monotonic counters. Only the driver, collector and learner write them.

    Programs are registered when the algorithm is built, so ``since_update.<program>`` counts env steps
    from the start of the run, not only after a first update (a gate such as ``{since_update.main: N}``
    must be able to open before any update ran). Episode ids are issued here, so they stay unique across
    collectors and across a resume that restores the counters.
    """

    def __init__(self) -> None:
        self.env_steps = 0
        self.episodes = 0
        self.updates: dict[str, int] = {}
        self.since_update: dict[str, int] = {}
        self.phase = ""
        self.phase_index = 0
        self._next_episode_id = 0
        self._t0 = time.monotonic()
        self._phase_start = (0, 0)  # env_steps, episodes when the phase started

    def register_program(self, program: str) -> None:
        self.updates.setdefault(program, 0)
        self.since_update.setdefault(program, self.env_steps)

    def new_episode_id(self) -> int:
        eid = self._next_episode_id
        self._next_episode_id += 1
        return eid

    def start_phase(self, name: str, index: int) -> None:
        self.phase, self.phase_index = name, index
        self._phase_start = (self.env_steps, self.episodes)

    @property
    def wall_s(self) -> float:
        return time.monotonic() - self._t0

    def add_env_steps(self, n: int) -> None:
        self.env_steps += n
        for program in self.since_update:
            self.since_update[program] += n

    def add_update(self, program: str, n: int = 1) -> None:
        self.register_program(program)
        self.updates[program] += n
        self.since_update[program] = 0

    def snapshot(self) -> CounterSnapshot:
        return CounterSnapshot(
            env_steps=self.env_steps,
            episodes=self.episodes,
            updates=MappingProxyType(dict(self.updates)),
            since_update=MappingProxyType(dict(self.since_update)),
            phase=self.phase,
            phase_index=self.phase_index,
            wall_s=self.wall_s,
            phase_env_steps=self.env_steps - self._phase_start[0],
            phase_episodes=self.episodes - self._phase_start[1],
        )

    def state_dict(self) -> dict:
        return {
            "env_steps": self.env_steps,
            "episodes": self.episodes,
            "updates": dict(self.updates),
            "since_update": dict(self.since_update),
            "next_episode_id": self._next_episode_id,
            "phase": self.phase,
            "phase_index": self.phase_index,
            "phase_start": self._phase_start,
            "wall_s": self.wall_s,
        }

    def load_state_dict(self, sd: dict) -> None:
        """Everything a resume needs to continue the schedule where it stopped (07 §4), wall time included."""
        self.env_steps, self.episodes = sd["env_steps"], sd["episodes"]
        self.updates, self.since_update = dict(sd["updates"]), dict(sd["since_update"])
        self._next_episode_id = sd["next_episode_id"]
        self.phase, self.phase_index = sd["phase"], sd["phase_index"]
        self._phase_start = tuple(sd["phase_start"])  # type: ignore[assignment]
        self._t0 = time.monotonic() - float(sd["wall_s"])
