"""Metric logging as an event hook (spec 06 §6, 07 §3): console summaries and a CSV of every trigger."""

from __future__ import annotations

import csv
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from ..core.events import Event

#: Long format: one row per metric value, so new metrics never change the columns.
CSV_FIELDS = ("phase", "env_steps", "episodes", "updates", "key", "value")


class MetricsLogger:
    """Appends every ``metrics`` event to a long-format CSV and prints a summary at most every ``every_s`` seconds.

    The file stays open; it is flushed with each console summary and at phase and run ends.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        every_s: float = 30.0,
        echo: Callable[[str], None] | None = None,
        output_dir: str | Path | None = None,
    ):
        """``path``: the CSV; default ``<output_dir>/metrics.csv`` (the run directory), none without either.
        ``echo``: where summaries go; default the ``hkrl`` logger."""
        if path is None and output_dir is not None:
            path = Path(output_dir) / "metrics.csv"
        self.path = Path(path) if path is not None else None
        self.every_s, self.echo = every_s, echo or logging.getLogger("hkrl").info
        self._last_print = 0.0
        self._steps0 = 0
        self._t0 = time.monotonic()
        self._latest: dict[str, float] = {}
        self._file: IO[str] | None = None
        self._writer: Any = None  # csv.writer has no public type

    def __call__(self, event: Event) -> None:
        if event.kind == "metrics":
            metrics = event.payload["metrics"]
            self._latest.update(metrics)
            self._write(str(event.payload.get("phase", "")), event, metrics)
            if time.monotonic() - self._last_print >= self.every_s:
                self._print(event)
        elif event.kind == "run_start":  # steps/s counts from here (a resume starts from its restored counters)
            self._steps0, self._t0 = event.counters.env_steps, time.monotonic()
        elif event.kind in ("phase_end", "run_end"):
            self._print(event)
            if event.kind == "run_end":
                self.close()

    def _write(self, phase: str, event: Event, metrics: dict[str, float]) -> None:
        if self.path is None:
            return
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            new = not self.path.exists()
            self._file = self.path.open("a", newline="")
            writer = csv.writer(self._file)
            self._writer = writer
            if new:
                writer.writerow(CSV_FIELDS)
        assert self._writer is not None
        c = event.counters
        updates = sum(c.updates.values())
        for key, value in metrics.items():
            if key in ("env_steps", "episodes", "updates"):
                continue
            self._writer.writerow((phase, c.env_steps, c.episodes, updates, key, value))

    def _print(self, event: Event) -> None:
        self._last_print = time.monotonic()
        if self._file is not None:
            self._file.flush()
        c = event.counters
        wall = time.monotonic() - self._t0
        sps = (c.env_steps - self._steps0) / max(wall, 1e-9)  # since run_start
        head = (
            f"[{c.phase or event.kind}] steps={c.env_steps} eps={c.episodes} "
            f"updates={sum(c.updates.values())} sps={sps:.0f}"
        )
        parts = [head]
        for key in ("train/return", "eval/return_mean", "main/loss/td"):
            if key in self._latest:
                parts.append(f"{key}={self._latest[key]:.3f}")
        self.echo(" ".join(parts))

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file, self._writer = None, None
