"""Checkpoints (spec 07 §4): save a run while it trains, resume it, evaluate it.

A checkpoint is ``<run dir>/checkpoints/ckpt-<updates>.pt``: the learner (model, target networks, optimizers,
stateful steps, the algorithm's random generators), the counters (schedule position and wall time included), the
driver's progress in the current phase (its episodes so far, fractional updates), the learner's weights version and
random-number states (torch, CUDA, the actor's). The newest checkpoint also has ``ckpt-<updates>.replay.pt``, every
replay buffer's contents and sampler state; older checkpoints keep only the learner, so a run holds one replay copy
on disk. A run resumes only from its newest checkpoint (the highest update count); older ones serve ``hkrl eval``.
There is no format version: a checkpoint is read by the code that wrote it.

Resume reads the run's frozen ``config.yaml`` (written when training starts) and assumes it is unchanged; to change
something on purpose (a bug fix), edit that file.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ..core.conditions import counter_value
from ..core.events import Event
from .build import BuildError

log = logging.getLogger(__name__)

_NAME = re.compile(r"^ckpt-(\d+)\.pt$")


def checkpoint_dir(output_dir: str | Path) -> Path:
    return Path(output_dir) / "checkpoints"


def checkpoints(output_dir: str | Path) -> list[Path]:
    """The run's checkpoints by update count, oldest first."""
    d = checkpoint_dir(output_dir)
    found = [(int(m.group(1)), p) for p in d.glob("ckpt-*.pt") if (m := _NAME.match(p.name))]
    return [p for _, p in sorted(found)]


def _buffers(run: Any) -> dict[str, Any]:
    """Every sink's replay buffer, by sink name (one buffer shared by two sinks is saved once)."""
    out: dict[str, Any] = {}
    for name, sink in run.runner.collector.sinks.items():
        buffer = getattr(sink, "buffer", None)
        if buffer is not None and all(buffer is not b for b in out.values()):
            out[name] = buffer
    return out


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def save(run: Any, output_dir: str | Path, keep: int = 3, replay: bool = True) -> Path:
    """Write a checkpoint of ``run`` (a ``Build``) and prune to the newest ``keep``. The hook calls it after an
    update (before the next collection), at the end, and when the run fails; the replay is never mid-write then."""
    counters = run.runner.counters
    total = sum(counters.updates.values())
    d = checkpoint_dir(output_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"ckpt-{total:09d}.pt"
    state = {
        "algorithm": run.algorithm.state_dict(),
        "counters": counters.state_dict(),
        "driver": run.runner.driver.state_dict(),
        "learner": run.runner.learner.state_dict(),
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
            "actor": run.runner.collector.actor.rng.get_state(),
        },
    }
    if replay:  # the replay first: a checkpoint file only appears once its replay is complete
        _atomic_save({n: b.state_dict() for n, b in _buffers(run).items()}, path.with_suffix(".replay.pt"))
    _atomic_save(state, path)
    for old in d.glob("ckpt-*.replay.pt"):  # only the newest checkpoint keeps the replay
        if old.name != path.with_suffix(".replay.pt").name:
            old.unlink()
    for old in checkpoints(output_dir)[:-keep] if keep > 0 else []:
        old.unlink()
    log.info("checkpoint %s (env steps %d, updates %d)", path, counters.env_steps, total)
    return path


def load(run: Any, path: str | Path, replay: bool = True) -> dict:
    """Restore ``run`` from a checkpoint: learner, counters, random states and, when ``replay`` and the checkpoint
    has one, the replay buffers. Returns the checkpoint's state."""
    if run.runner.driver.remote_learner:
        raise BuildError("resume from a checkpoint needs the SyncDriver: the AsyncDriver's learner is a process")
    path = Path(path)
    state = torch.load(path, weights_only=False)
    run.algorithm.load_state_dict(state["algorithm"])
    run.runner.counters.load_state_dict(state["counters"])
    run.runner.driver.load_state_dict(state["driver"])
    run.runner.learner.load_state_dict(state["learner"])
    rng = state["rng"]
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    run.runner.collector.actor.rng.set_state(rng["actor"])
    replay_path = path.with_suffix(".replay.pt")
    if replay and replay_path.exists():
        stored = torch.load(replay_path, weights_only=False)
        for name, buffer in _buffers(run).items():
            if name in stored:
                buffer.load_state_dict(stored[name])
    elif replay:
        log.warning("%s has no replay (only the newest checkpoint keeps it): resuming with empty replay", path)
    run.algorithm.after_load()
    return state


class Checkpoint:
    """Event hook (06 §6) that saves the run every ``every`` of a run-wide counter (``{updates: 1000}``: all
    programs' updates; also ``updates.<program>``, ``env_steps``, ``episodes``, ``wall_s``), checked after each
    update, at the end, and when the run fails (an error, Ctrl+C). Keeps the newest ``keep``; ``replay: false``
    saves only the learner. Without a run directory (library use) it saves nothing."""

    def __init__(
        self,
        every: Mapping[str, float] | None = None,
        keep: int = 3,
        replay: bool = True,
        run: Any = None,
        output_dir: str | Path | None = None,
    ) -> None:
        if run is None:
            raise BuildError("Checkpoint needs the run (the CLI passes it)")
        self.output_dir = Path(output_dir) if output_dir is not None else None
        if self.output_dir is None:  # library use: nothing to save to
            return
        if run.runner.driver.remote_learner:
            raise BuildError(
                "hooks.checkpoint needs the SyncDriver: the AsyncDriver's learner state is in its process "
                "(run it with ~hooks.checkpoint)"
            )
        self.counter, self.interval = None, 0.0
        if every:
            if len(every) != 1:
                raise BuildError(f"Checkpoint.every names one counter, got {sorted(every)}")
            ((self.counter, interval),) = every.items()
            if str(self.counter).startswith("phase."):
                raise BuildError("Checkpoint.every needs a run-wide counter; phase.* restarts at every phase")
            self.interval = float(interval)
            try:
                counter_value(run.runner.counters.snapshot(), self.counter)  # an unknown counter fails now
            except ValueError as e:
                raise BuildError(f"Checkpoint.every: {e}") from None
        self.run, self.keep, self.replay = run, int(keep), bool(replay)
        self._next = self._after(run.runner.counters.snapshot())

    def _after(self, counters: Any) -> float:
        if self.counter is None or self.interval <= 0:
            return float("inf")
        return (counter_value(counters, self.counter) // self.interval + 1) * self.interval

    def __call__(self, event: Event) -> None:
        if self.output_dir is None:
            return
        if event.kind == "update_end" and counter_value(event.counters, self.counter or "updates") >= self._next:
            self.save()
            self._next = self._after(event.counters)
        elif event.kind == "run_end":
            self.save()
        elif event.kind == "run_failed":
            try:
                self.save()
            except Exception:  # never hide the run's own error
                log.exception("could not save a checkpoint of the failed run")

    def save(self) -> Path:
        assert self.output_dir is not None
        return save(self.run, self.output_dir, self.keep, self.replay)
