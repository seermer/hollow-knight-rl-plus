"""The TensorBoard hook writes metrics and per-episode results, x-axis env steps."""

import shutil
import uuid
from pathlib import Path

import pytest

from hollow_knight_rl_plus.core.counters import CounterSnapshot
from hollow_knight_rl_plus.core.env import EpisodeSummary
from hollow_knight_rl_plus.core.events import Event

pytest.importorskip("tensorboard")


def test_metrics_and_episodes_reach_tensorboard():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from hollow_knight_rl_plus.runtime.tensorboard import TensorBoardLogger

    d = Path("outputs/test_scratch") / uuid.uuid4().hex[:8]
    try:
        tb = TensorBoardLogger(d)
        tb(Event("metrics", CounterSnapshot(env_steps=10), {"metrics": {"main/loss/td": 0.5, "env_steps": 10.0}}))
        ep = EpisodeSummary(1, 20, 3.0, True, False, tags=("eval",), extra={"win": 1.0, "note": "x"})
        tb(Event("episode_end", CounterSnapshot(env_steps=30), {"summary": ep}))
        tb(Event("run_end", CounterSnapshot(env_steps=30), {}))
        acc = EventAccumulator(str(d))
        acc.Reload()
        tags = set(acc.Tags()["scalars"])
        assert {"main/loss/td", "episode/eval/return", "episode/eval/win", "episode/eval/length"} <= tags
        assert "env_steps" not in tags and "episode/eval/note" not in tags
        assert acc.Scalars("episode/eval/win")[0].step == 30 and acc.Scalars("main/loss/td")[0].value == 0.5
    finally:
        shutil.rmtree(d, ignore_errors=True)
