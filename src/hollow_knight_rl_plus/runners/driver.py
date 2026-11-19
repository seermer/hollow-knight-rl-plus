"""Drivers realise schedules (spec 06 §5). v1: ``SyncDriver``, same process and thread."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..core.conditions import condition
from ..core.counters import Counters
from ..core.env import EpisodeSummary
from ..core.events import EventBus
from ..core.learning import UpdateBudget
from .collector import Collector
from .learner import Learner
from .schedule import ON_ENTER, Phase, Schedule


class ScheduleError(ValueError):
    """A schedule the driver cannot realise (checked before anything runs)."""


@dataclass
class RunReport:
    metrics: dict[str, float] = field(default_factory=dict)  # latest value of every metric
    history: list[dict[str, float]] = field(default_factory=list)  # metrics after each trigger, with counters
    wall_s: float = 0.0


def episode_metrics(prefix: str, episodes: list[EpisodeSummary]) -> dict[str, float]:
    if not episodes:
        return {}
    n = len(episodes)
    out = {
        f"{prefix}/return": sum(e.return_ for e in episodes) / n,
        f"{prefix}/length": sum(e.length for e in episodes) / n,
        f"{prefix}/episodes": float(n),
        f"{prefix}/valid": sum(e.valid for e in episodes) / n,
    }
    # numeric extras the env reports per episode (e.g. win, reward/<term>, end/<reason>): mean over episodes,
    # counting episodes that did not report a key as 0
    extras = sorted({k for e in episodes for k, v in e.extra.items() if isinstance(v, (int, float))})
    for k in extras:
        out[f"{prefix}/{k}"] = sum(float(e.extra.get(k, 0.0)) for e in episodes) / n
    return out


class SyncDriver:
    """Collect and learn alternately in one thread.

    ``episode_end``: collect full episodes, park the env, run ``ratio × steps`` (or ``per_trigger``)
    updates, publish weights. ``every_k_steps``: collect ``target.steps`` steps, then the same.
    ``now``: learn only. ``continuous`` needs an async driver and is rejected.
    """

    def __init__(self, counters: Counters, events: EventBus | None = None) -> None:
        self.counters = counters
        self.events = events or EventBus()
        self.phase_state = self._fresh_phase_state()
        self._entering = True

    @staticmethod
    def _fresh_phase_state() -> dict:
        """What the current phase has accumulated: its episodes (for the phase summary) and the fractional
        updates a replay ratio carries to the next trigger. Saved in checkpoints so a resume continues the phase."""
        return {"episodes": [], "carry": 0.0}

    def state_dict(self) -> dict:
        return {"phase_state": {"episodes": list(self.phase_state["episodes"]), "carry": self.phase_state["carry"]}}

    def load_state_dict(self, sd: dict) -> None:
        self.phase_state = dict(sd["phase_state"])

    def validate(self, schedule: Schedule, can_park: bool) -> None:
        for phase in schedule:
            unknown = sorted(set(phase.on_enter) - ON_ENTER)
            if unknown:
                raise ScheduleError(
                    f"phase {phase.name!r}: unknown on_enter actions {unknown}; known: {sorted(ON_ENTER)}"
                )
            if phase.collect is None and phase.learn is None:
                raise ScheduleError(f"phase {phase.name!r} neither collects nor learns")
            learn = phase.learn
            if learn is None:
                continue
            if learn.trigger == "continuous":
                raise ScheduleError(f"phase {phase.name!r}: trigger 'continuous' needs an async driver")
            if learn.trigger == "now" and (phase.collect is not None or learn.per_trigger is None):
                raise ScheduleError(
                    f"phase {phase.name!r}: trigger 'now' learns without collecting, per_trigger at a time"
                )
            if learn.trigger in ("episode_end", "every_k_steps") and phase.collect is None:
                raise ScheduleError(f"phase {phase.name!r}: trigger {learn.trigger!r} needs a collect spec")
            if learn.trigger == "episode_end" and not can_park:
                raise ScheduleError(f"phase {phase.name!r} learns between episodes, but the env cannot park (02 §2.2)")
            if learn.trigger == "episode_end" and phase.collect is not None:
                t = phase.collect.target
                if t.episodes is None and not t.finish_episode:
                    raise ScheduleError(
                        f"phase {phase.name!r}: episode_end learning needs a collect target that ends at an episode "
                        "end (episodes, or finish_episode); otherwise the env would be parked mid-episode"
                    )
            if learn.trigger == "every_k_steps" and (phase.collect is None or phase.collect.target.steps is None):
                raise ScheduleError(f"phase {phase.name!r}: every_k_steps needs collect.target.steps")
            if learn.ratio is None and learn.per_trigger is None:
                raise ScheduleError(f"phase {phase.name!r}: learn needs ratio or per_trigger")

    #: whether the learner's state lives in another process (a checkpoint must not read this one's copy)
    remote_learner = False

    def run(self, schedule: Schedule, collector: Collector, learner: Learner, resume: bool = False) -> RunReport:
        """Run the phases in order. ``resume``: continue at the counters' phase (restored from a checkpoint),
        keeping where that phase started. A run that raises emits ``run_failed`` first (a checkpoint saves then)."""
        self.validate(schedule, collector.env.can_park)
        report = RunReport()
        start = time.monotonic()
        first = self.counters.phase_index if resume else 0
        self.events.emit("run_start", self.counters.snapshot(), resumed=resume)
        try:
            for index, phase in enumerate(schedule):
                if index < first:
                    continue
                resumed = resume and index == first  # continue the phase: no on_enter, its state kept
                if not resumed:
                    self.counters.start_phase(phase.name, index)
                    self.phase_state = self._fresh_phase_state()
                self._entering = not resumed
                self.events.emit("phase_start", self.counters.snapshot(), phase=phase.name)
                self._run_phase(phase, collector, learner, report)
                self.events.emit("phase_end", self.counters.snapshot(), phase=phase.name)
        except BaseException as e:  # Ctrl+C included: the learning so far is kept
            self.events.emit("run_failed", self.counters.snapshot(), error=repr(e))
            raise
        report.wall_s = time.monotonic() - start
        report.metrics["run/wall_h"] = report.wall_s / 3600
        self.events.emit("run_end", self.counters.snapshot(), metrics=dict(report.metrics))
        return report

    health_every_s: float = 60.0
    _last_health: float = 0.0

    def _env_health(self, collector: Collector) -> dict[str, float]:
        """The env's own health summary (``run_info``, optional), at most every ``health_every_s``."""
        info = getattr(collector.env, "run_info", None)
        now = time.monotonic()
        if info is None or now - self._last_health < self.health_every_s:
            return {}
        self._last_health = now
        return {f"env/{k}": float(v) for k, v in info().items()}

    def _enter(self, phase: Phase, collector: Collector) -> None:
        """``clear_buffer``: forget what the run's replay holds (every sink's buffer), e.g. random warm-up data
        before an on-policy phase, whose rollouts must come from the policy alone."""
        if "clear_buffer" in phase.on_enter:
            for sink in collector.sinks.values():
                buffer = getattr(sink, "buffer", None)
                if buffer is not None:
                    buffer.clear()

    def _run_phase(self, phase: Phase, collector: Collector, learner: Learner, report: RunReport) -> None:
        if self._entering:
            self._enter(phase, collector)
        until = condition(phase.until)
        gate = condition(phase.learn.when) if phase.learn is not None and phase.learn.when is not None else None
        default_selector = collector.actor.selector
        if phase.collect is not None:
            collector.set_actor_mode(phase.collect.mode)
            collector.actor.set_selector(phase.collect.selector or default_selector)
            collector.tags = phase.collect.tags
        state = self.phase_state
        phase_episodes: list[EpisodeSummary] = state["episodes"]
        try:
            while not until(self.counters.snapshot(), report.metrics):
                metrics: dict[str, float] = {}
                steps = 0
                if phase.collect is not None:
                    got = collector.collect(phase.collect.target, phase.collect.sinks)
                    steps = got.steps
                    metrics.update(episode_metrics(phase.collect.mode, got.episodes))
                    metrics.update(self._env_health(collector))
                    phase_episodes.extend(got.episodes)
                    for ep in got.episodes:
                        self.events.emit("episode_end", self.counters.snapshot(), summary=ep)
                learn = phase.learn
                if learn is not None and (gate is None or gate(self.counters.snapshot(), report.metrics)):
                    if learn.per_trigger is not None:
                        n = learn.per_trigger
                    else:  # replay ratio; fractional updates carry over to the next trigger
                        state["carry"] += (learn.ratio or 0.0) * steps
                        n = int(state["carry"])
                        state["carry"] -= n
                    if n > 0:
                        if learn.trigger == "episode_end":
                            collector.park()
                        self.events.emit("update_start", self.counters.snapshot(), updates=n)
                        up = learner.update(
                            UpdateBudget(
                                updates=n,
                                wall_s=learn.max_wall_s,
                                programs=learn.programs,
                                rollout_tail=collector.rollout_tail() if learn.trigger == "every_k_steps" else None,
                            )
                        )
                        learner.maybe_publish()
                        metrics.update(up.metrics)
                        self.events.emit("update_end", self.counters.snapshot(), report=up)
                if metrics:
                    report.metrics.update(metrics)
                    snap = self.counters.snapshot()
                    row = {
                        **metrics,
                        "env_steps": float(snap.env_steps),
                        "episodes": float(snap.episodes),
                        "updates": float(sum(snap.updates.values())),
                    }
                    report.history.append(row)
                    self.events.emit("metrics", snap, metrics=row, phase=phase.name)
            if phase_episodes:  # phase-level summary, e.g. eval/return_mean over every eval episode
                means = episode_metrics(phase.name, phase_episodes)
                summary = {f"{k}_mean": v for k, v in means.items() if k != f"{phase.name}/episodes"}
                summary[f"{phase.name}/episodes"] = float(len(phase_episodes))
                report.metrics.update(summary)
                self.events.emit("metrics", self.counters.snapshot(), metrics=summary, phase=phase.name)
        finally:
            # episodes never span phases: the next phase may use another mode, selector or sinks
            collector.abandon_episode()
            collector.actor.set_selector(default_selector)
            collector.tags = ()
