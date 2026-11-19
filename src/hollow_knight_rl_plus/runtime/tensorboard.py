"""Live dashboard: run metrics and per-episode results as TensorBoard scalars (an event hook, 07 §3).

    tensorboard --logdir outputs

Needs the ``tb`` extra. The x-axis is environment steps. ``episode/<mode>/*`` has one point per episode (return,
length, win, reward per term, how it ended); everything else is the run's metrics as the driver reports them
(losses, phase summaries, ``env/*`` health).
"""

from __future__ import annotations

from pathlib import Path

from ..core.events import Event


class TensorBoardLogger:
    def __init__(self, log_dir: str | Path | None = None, flush_secs: int = 10, output_dir: str | Path | None = None):
        """``log_dir``: default ``<output_dir>/tb`` (the run directory); with neither, the dashboard is off."""
        from torch.utils.tensorboard import SummaryWriter

        if log_dir is None and output_dir is not None:
            log_dir = Path(output_dir) / "tb"
        self.log_dir = Path(log_dir) if log_dir is not None else None
        if self.log_dir is None:
            self.writer = None
            return

        self.writer = SummaryWriter(str(self.log_dir), flush_secs=flush_secs)

    def __call__(self, event: Event) -> None:
        if self.writer is None:
            return
        step = event.counters.env_steps
        if event.kind == "metrics":
            for key, value in event.payload["metrics"].items():
                if key not in ("env_steps", "episodes", "updates"):
                    self.writer.add_scalar(key, float(value), step)
        elif event.kind == "episode_end":
            ep = event.payload["summary"]
            mode = "eval" if "eval" in ep.tags else "train"
            self.writer.add_scalar(f"episode/{mode}/return", ep.return_, step)
            self.writer.add_scalar(f"episode/{mode}/length", ep.length, step)
            self.writer.add_scalar(f"episode/{mode}/valid", float(ep.valid), step)
            for key, value in ep.extra.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(f"episode/{mode}/{key}", float(value), step)
        elif event.kind == "run_end":
            self.writer.flush()
            self.writer.close()
