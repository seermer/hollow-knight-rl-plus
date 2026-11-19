"""``AsyncDriver``: the learner in its own process (spec 06 §5).

The collector keeps the env and the actor in this process; a learner process rebuilds the run from the same
config and owns the algorithm and the replay buffer. They talk only through the three channels of 00 §4:

- **data out**: each sink that writes a buffer (``BufferSink``) is replaced here by a ``QueueSink`` that ships
  its calls in batches to the learner process, where the run's own sink applies them to the learner's buffer;
  other sinks (episode files) stay here;
- **weights in**: ``SharedWeightSync`` keeps the acting modules' weights in shared memory; the learner process
  writes a version, the actor polls it;
- **counters**: the collector's counts go to the learner process with each collected chunk, its update counts
  and metrics come back as reports.

A phase's learn spec is a target, realised by throttling: the learner may run ``ratio × steps`` updates for
the steps of the phase that reached it (or ``per_trigger`` per collected chunk; ``continuous`` without either:
as many as it can), and the collector waits when the learner falls more than ``max_lag_updates`` behind. At a
phase end the learner finishes the updates the phase allows before the next phase starts, so the ratio holds
per phase. Learning never parks the env: it runs while the game plays.

On-policy programs (``RolloutSource``) need each rollout collected by the weights that learn from it, which
collecting while learning cannot give; they are refused (use ``SyncDriver``).
"""

from __future__ import annotations

import copy
import logging
import multiprocessing
import queue
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import inf
from typing import Any

import torch
from tensordict import TensorDict

from ..core.conditions import condition
from ..core.counters import Counters
from ..core.env import EpisodeSummary
from ..core.events import EventBus
from ..core.learning import UpdateBudget
from ..core.sync import WeightsPacket
from .collector import Collector
from .driver import RunReport, ScheduleError, SyncDriver, episode_metrics
from .learner import Learner
from .schedule import ON_ENTER, Phase, Schedule

log = logging.getLogger(__name__)
_CTX = multiprocessing.get_context("spawn")


# --- channels -------------------------------------------------------------------------------------


def _pack(td: TensorDict) -> tuple[list[int], dict[tuple[str, ...], Any]]:
    """A TensorDict as plain numpy arrays (pickled through the pipe; no shared-memory handle per tensor)."""
    leaves = td.items(include_nested=True, leaves_only=True)
    return list(td.batch_size), {(k,) if isinstance(k, str) else tuple(k): v.detach().cpu().numpy() for k, v in leaves}


def _unpack(packed: tuple[list[int], dict[tuple[str, ...], Any]]) -> TensorDict:
    batch, leaves = packed
    return TensorDict({k: torch.from_numpy(v) for k, v in leaves.items()}, batch_size=batch)


class QueueSink:
    """A ``StepSink`` that forwards to the sink of the same name in the learner process (``write`` in batches of
    ``batch`` records; ``invalidate``, ``end_episode`` and ``flush`` send what is pending first, so the learner
    process sees every call in order)."""

    def __init__(self, name: str, inbox: Any, batch: int = 64) -> None:
        self.name, self.inbox, self.batch = name, inbox, batch
        self._pending: list[TensorDict] = []

    def write(self, record: TensorDict) -> None:
        self._pending.append(record)
        if len(self._pending) >= self.batch:
            self.flush()

    def invalidate(self, episode_id: int, t_from: int) -> None:
        self.flush()
        self.inbox.put(("sink", self.name, "invalidate", (episode_id, t_from)))

    def end_episode(self, summary: EpisodeSummary) -> None:
        self.flush()
        self.inbox.put(("sink", self.name, "end_episode", (summary,)))

    def flush(self) -> None:
        if self._pending:
            self.inbox.put(("records", self.name, _pack(TensorDict.cat(self._pending))))
            self._pending = []

    def close(self) -> None:
        self.flush()


class SharedWeightSync:
    """``WeightSync`` across processes (04 §4.2): the acting modules' tensors live in shared memory. ``publish``
    (learner process) copies the model in under a lock and bumps the version; ``poll`` (actor) copies a new
    version out, never blocking on the learner for longer than that copy. Stateful acting-time steps travel with
    the version through a small queue: every publish queues a copy of ``(version, steps)``, and ``poll`` delivers
    a version only together with its own steps."""

    def __init__(self, model: Any, modules: Sequence[str]) -> None:
        prefixes = tuple(f"blocks.{m}." for m in modules)
        self.shared = {
            k: v.detach().to("cpu", copy=True).share_memory_()
            for k, v in model.state_dict().items()
            if k.startswith(prefixes)
        }
        self.version = _CTX.Value("q", -1, lock=False)
        self.lock = _CTX.Lock()
        self.steps: Any = _CTX.Queue()
        self._delivered = -1
        self._arrived: dict[int, dict[str, dict]] = {}  # step states received, by version

    def publish(self, model: Any, version: int, steps: dict[str, dict] | None = None) -> None:
        state = model.state_dict()
        snapshot = copy.deepcopy(steps or {})  # the learner keeps changing its own tensors in place
        with self.lock, torch.no_grad():
            for k, t in self.shared.items():
                t.copy_(state[k])
            self.steps.put((version, snapshot))  # queued before the version shows
            self.version.value = version

    def poll(self) -> WeightsPacket | None:
        """The newest version, once its step states have arrived; until then ``None`` (the actor keeps the last
        packet). Never waits."""
        if self.version.value == self._delivered:
            return None
        while True:
            try:
                sent, steps = self.steps.get_nowait()
            except queue.Empty:
                break
            self._arrived[sent] = steps
        with self.lock:
            version = int(self.version.value)
            if version not in self._arrived:
                return None
            state = {k: t.clone() for k, t in self.shared.items()}
        steps = self._arrived[version]
        self._arrived = {v: s for v, s in self._arrived.items() if v > version}
        self._delivered = version
        return WeightsPacket(version=version, state=state, steps=steps, created_at=time.time())


@dataclass
class Spawn:
    """What the learner process needs to rebuild the run: the config given to ``build_run``, the registry it was
    built with (its components pickle by reference, so plugins need not be loaded again), the learner device."""

    config: dict
    registry: Any
    device: str | None = None


# --- the learner process ------------------------------------------------------------------------


class _LearnerProcess:
    def __init__(self, spawn: Spawn, inbox: Any, outbox: Any, sync: SharedWeightSync, publish_every: int) -> None:
        from .build import build_run

        build = build_run(spawn.config, spawn.registry, device=spawn.device)
        self.algorithm = build.algorithm
        self.counters: Counters = build.runner.counters
        self.sinks = {n: s for n, s in build.runner.collector.sinks.items() if getattr(s, "buffer", None) is not None}
        self.learner = Learner(self.algorithm, sync, publish_every)
        self.inbox, self.outbox = inbox, outbox
        self.learn: Any = None
        self.steps = self.triggers = self.done = 0
        self.ending = False

    def allowed(self) -> float:
        learn = self.learn
        if learn is None:
            return 0
        if learn.ratio is not None:
            return int(learn.ratio * self.steps)
        if learn.per_trigger is not None:
            return float("inf") if learn.trigger == "now" else learn.per_trigger * self.triggers
        return float("inf")  # continuous, as fast as it can

    def handle(self, msg: tuple) -> bool:
        kind = msg[0]
        if kind == "records":
            _, name, packed = msg
            td = _unpack(packed)
            for i in range(td.batch_size[0]):
                self.sinks[name].write(td[i : i + 1])
        elif kind == "sink":
            _, name, method, args = msg
            getattr(self.sinks[name], method)(*args)
        elif kind == "counters":
            _, env_steps, episodes = msg
            self.counters.add_env_steps(env_steps - self.counters.env_steps)
            self.counters.episodes = episodes
        elif kind == "phase":
            _, index, name, learn, on_enter = msg
            self.counters.start_phase(name, index)
            if "clear_buffer" in on_enter:
                for sink in self.sinks.values():
                    sink.buffer.clear()
            self.learn, self.steps, self.triggers, self.done, self.ending = learn, 0, 0, 0, False
        elif kind == "mark":
            self.steps += msg[1]
            self.triggers += msg[2]
        elif kind == "phase_end":
            self.ending = True
        elif kind == "stop":
            return False
        return True

    def gate_open(self) -> bool:
        when = self.learn.when if self.learn is not None else None
        return when is None or condition(when)(self.counters.snapshot(), {})

    def update(self, chunk: int) -> None:
        learn = self.learn
        owed = self.allowed() - self.done
        n = int(min(owed, chunk if learn.per_trigger is None else learn.per_trigger))
        if n <= 0 or not self.gate_open():
            return
        report = self.algorithm.update(UpdateBudget(updates=n, wall_s=learn.max_wall_s, programs=learn.programs))
        self.done += max(report.updates.values(), default=0)  # a budget of n runs n updates of each program
        self.learner.updates_since_publish += sum(report.updates.values())
        self.learner.maybe_publish()
        self.outbox.put(("update", dict(report.updates), dict(report.metrics), self.learner.version))

    def run(self) -> None:
        self.learner.publish_weights()  # version 0: what the actor starts from
        self.outbox.put(("ready", self.learner.version))
        chunk = 8
        while True:
            busy = self.learn is not None and self.allowed() > self.done and self.gate_open() and not self.ending
            try:
                msg = self.inbox.get_nowait() if busy else self.inbox.get(timeout=0.05)
            except queue.Empty:
                msg = None
            if msg is not None:
                if not self.handle(msg):
                    return
                continue  # take everything queued before learning more
            if self.ending:  # finish the updates still owed; an unlimited budget (continuous) ends with the phase
                while self.learn is not None and self.learn.trigger != "now" and self.done < self.allowed() < inf:
                    if not self.gate_open():
                        break
                    self.update(chunk)
                self.outbox.put(("phase_done", self.learner.version))
                self.learn, self.ending = None, False
            elif busy:
                self.update(chunk)


def _learner_main(spawn: Spawn, inbox: Any, outbox: Any, sync: SharedWeightSync, publish_every: int) -> None:
    try:
        torch.set_num_threads(max(1, torch.get_num_threads() // 2))
        _LearnerProcess(spawn, inbox, outbox, sync, publish_every).run()
    except BaseException:  # noqa: BLE001 - reported to the driver, which raises it in the collector process
        outbox.put(("error", traceback.format_exc()))


# --- the driver ---------------------------------------------------------------------------------


class AsyncDriver(SyncDriver):
    """Collector here, learner in a spawned process (see the module docstring).

    - ``spawn`` is filled by the builder (the run's config); ``batch_records`` records go per data message.
    - ``max_lag_updates``: how far the learner may fall behind a phase's ``ratio`` before the collector waits.
    - ``start_timeout_s``: time allowed for the learner process to build the run and publish version 0.
    """

    def __init__(
        self,
        counters: Counters,
        events: EventBus | None = None,
        spawn: Spawn | None = None,
        batch_records: int = 64,
        max_lag_updates: int = 256,
        start_timeout_s: float = 300.0,
        publish_every: int = 1,
    ) -> None:
        super().__init__(counters, events)
        self.spawn, self.batch_records, self.max_lag_updates = spawn, batch_records, max_lag_updates
        self.start_timeout_s, self.publish_every = start_timeout_s, publish_every
        self.wait_s = 0.0
        self._metrics: dict[str, float] = {}

    def validate(self, schedule: Schedule, can_park: bool) -> None:
        for phase in schedule:
            unknown = sorted(set(phase.on_enter) - ON_ENTER)
            if unknown:
                raise ScheduleError(f"phase {phase.name!r}: unknown on_enter actions {unknown}")
            if phase.collect is None and phase.learn is None:
                raise ScheduleError(f"phase {phase.name!r} neither collects nor learns")
            learn = phase.learn
            if learn is None:
                continue
            if learn.trigger == "now" and (phase.collect is not None or learn.per_trigger is None):
                raise ScheduleError(
                    f"phase {phase.name!r}: trigger 'now' learns without collecting, per_trigger at a time"
                )
            if learn.trigger != "now" and phase.collect is None:
                raise ScheduleError(f"phase {phase.name!r}: trigger {learn.trigger!r} needs a collect spec")
            if learn.trigger == "every_k_steps" and phase.collect is not None and phase.collect.target.steps is None:
                raise ScheduleError(f"phase {phase.name!r}: every_k_steps needs collect.target.steps")

    # --- process lifecycle ----------------------------------------------------------------------
    def _start(self, collector: Collector, learner: Learner) -> None:
        if self.spawn is None:
            raise ScheduleError("AsyncDriver needs the run config to start its learner process (built by build_run)")
        on_policy = learner.algorithm.on_policy_programs()
        if on_policy:
            raise ScheduleError(
                f"AsyncDriver: programs {on_policy} learn on-policy (each rollout must come from the weights that "
                "learn from it); use the sync driver"
            )
        self.inbox, self.outbox = _CTX.Queue(), _CTX.Queue()
        self.sync = SharedWeightSync(learner.algorithm.model, learner.algorithm.acting_modules())
        self._local_sinks = collector.sinks
        replaced = {n: s for n, s in collector.sinks.items() if getattr(s, "buffer", None) is not None}
        collector.sinks = {
            n: QueueSink(n, self.inbox, self.batch_records) if n in replaced else s for n, s in collector.sinks.items()
        }
        self._local_sync, collector.sync = collector.sync, self.sync
        self.process = _CTX.Process(
            target=_learner_main,
            args=(self.spawn, self.inbox, self.outbox, self.sync, self.publish_every),
            name="hkrl-learner",
            daemon=True,
        )
        self.process.start()
        self._receive(until="ready", timeout=self.start_timeout_s)
        # the first complete packet (weights with their step state) before the first decision; polls never wait
        deadline = time.monotonic() + self.start_timeout_s
        while (packet := self.sync.poll()) is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"no weights from the learner process within {self.start_timeout_s}s")
            time.sleep(0.01)
        collector.actor.load_weights(packet)

    def _stop(self, collector: Collector) -> None:
        collector.sinks, collector.sync = self._local_sinks, self._local_sync
        if getattr(self, "process", None) is None:
            return
        if self.process.is_alive():
            self.inbox.put(("stop",))
            self.process.join(timeout=30)
        if self.process.is_alive():
            self.process.terminate()
        self.process = None

    def _receive(self, until: str | None = None, timeout: float = 0.0) -> None:
        """Merge learner reports; with ``until``, block until that message arrives (or fail after ``timeout``)."""
        deadline = time.monotonic() + timeout
        while True:
            wait = max(0.0, deadline - time.monotonic()) if until is not None else 0.0
            try:
                msg = self.outbox.get(timeout=min(wait, 1.0)) if until is not None else self.outbox.get_nowait()
            except queue.Empty:
                if until is None:
                    return
                if not self.process.is_alive():
                    raise RuntimeError(f"the learner process exited (code {self.process.exitcode})") from None
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"no {until!r} from the learner process within {timeout:.0f} s") from None
                continue
            kind = msg[0]
            if kind == "error":
                raise RuntimeError(f"the learner process failed:\n{msg[1]}")
            if kind == "update":
                _, updates, metrics, _version = msg
                for program, n in updates.items():
                    if n:
                        self.counters.add_update(program, n)
                self._metrics.update(metrics)
            if kind == until:
                return

    # --- phases ---------------------------------------------------------------------------------
    remote_learner = True

    def run(self, schedule: Schedule, collector: Collector, learner: Learner, resume: bool = False) -> RunReport:
        self._start(collector, learner)
        try:
            return super().run(schedule, collector, learner, resume)
        finally:
            self._stop(collector)

    def _send_counters(self) -> None:
        self.inbox.put(("counters", self.counters.env_steps, self.counters.episodes))

    def _run_phase(self, phase: Phase, collector: Collector, learner: Learner, report: RunReport) -> None:
        until = condition(phase.until)
        learn = phase.learn
        self._metrics: dict[str, float] = {}
        self._send_counters()
        self.inbox.put(("phase", self.counters.phase_index, phase.name, learn, list(phase.on_enter)))
        start_updates = dict(self.counters.updates)
        phase_steps = 0
        default_selector = collector.actor.selector
        if phase.collect is not None:
            collector.set_actor_mode(phase.collect.mode)
            collector.actor.set_selector(phase.collect.selector or default_selector)
            collector.tags = phase.collect.tags
        phase_episodes: list[EpisodeSummary] = []
        try:
            while not until(self.counters.snapshot(), report.metrics):
                metrics: dict[str, float] = {}
                if phase.collect is not None:
                    got = collector.collect(phase.collect.target, phase.collect.sinks)
                    phase_steps += got.steps
                    metrics.update(episode_metrics(phase.collect.mode, got.episodes))
                    metrics.update(self._env_health(collector))
                    phase_episodes += got.episodes
                    for ep in got.episodes:
                        self.events.emit("episode_end", self.counters.snapshot(), summary=ep)
                    self._send_counters()
                    self.inbox.put(("mark", got.steps, 1))
                    self._throttle(learn, phase_steps, start_updates)
                else:  # learn only: wait for the learner's reports
                    self._receive(until="update", timeout=self.start_timeout_s)
                self._receive()
                metrics.update(self._metrics)
                self._metrics = {}
                if metrics:
                    self._history(report, metrics, phase)
            for sink in collector.sinks.values():
                sink.flush()
            collector.abandon_episode()
            for sink in collector.sinks.values():
                sink.flush()
            self.inbox.put(("phase_end",))
            self._receive(until="phase_done", timeout=self.start_timeout_s)
            if self._metrics:
                self._history(report, dict(self._metrics), phase)
            if phase_episodes:
                means = episode_metrics(phase.name, phase_episodes)
                summary = {f"{k}_mean": v for k, v in means.items() if k != f"{phase.name}/episodes"}
                summary[f"{phase.name}/episodes"] = float(len(phase_episodes))
                report.metrics.update(summary)
                self.events.emit("metrics", self.counters.snapshot(), metrics=summary, phase=phase.name)
            report.metrics["async/collector_wait_s"] = self.wait_s
        finally:
            collector.abandon_episode()
            collector.actor.set_selector(default_selector)
            collector.tags = ()

    def _throttle(self, learn: Any, phase_steps: int, start_updates: Mapping[str, int]) -> None:
        """Wait while the learner is more than ``max_lag_updates`` behind the phase's ratio (per program)."""
        if learn is None or learn.ratio is None:
            return
        t0 = time.monotonic()

        def done() -> int:
            return max((n - start_updates.get(p, 0) for p, n in self.counters.updates.items()), default=0)

        while learn.ratio * phase_steps - done() > self.max_lag_updates:
            self._receive(until="update", timeout=self.start_timeout_s)
        self.wait_s += time.monotonic() - t0

    def _history(self, report: RunReport, metrics: Mapping[str, float], phase: Phase) -> None:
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
