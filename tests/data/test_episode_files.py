"""EpisodeFileSink: layout, metadata, invalidation, budgets and retention (spec 03 §4)."""

import json
import shutil
import uuid
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.core.env import EpisodeSummary
from hollow_knight_rl_plus.data.episodes import EpisodeFileSink, load_episode

SCRATCH = Path(__file__).resolve().parents[2] / "outputs" / "test_scratch"


@pytest.fixture
def root():
    d = SCRATCH / uuid.uuid4().hex[:8]
    yield d
    shutil.rmtree(d, ignore_errors=True)


def rec(eid: int, t: int, channels: int = 1) -> TensorDict:
    g = torch.Generator().manual_seed(eid * 1000 + t)
    return TensorDict(
        {
            "episode_id": torch.tensor([eid]),
            "t": torch.tensor([t]),
            "obs": {"pixels": torch.randint(0, 256, (1, channels, 18, 32), dtype=torch.uint8, generator=g)},
            "reward": torch.tensor([float(t)]),
        },
        batch_size=[1],
    )


def episode(sink, eid, n, channels=1, **summary):
    for t in range(n):
        sink.write(rec(eid, t, channels))
    sink.end_episode(EpisodeSummary(eid, n - 1, float(n), True, False, **summary))


@pytest.mark.parametrize("channels", [1, 3])
def test_layout_meta_and_lossless_video(root, channels):
    sink = EpisodeFileSink(str(root), run_meta={"scenario": "hornet_1"})
    episode(sink, 3, 5, channels, tags=("eval",), extra={"win": 1.0, "reward/dealt": 2.5})
    sink.close()
    meta, records = load_episode(root / "ep00000003")
    assert meta["records"] == 5 and meta["valid"] and meta["schema_version"] == 2
    assert meta["tags"] == ["eval"] and meta["extra"]["win"] == 1.0 and meta["run"]["scenario"] == "hornet_1"
    assert meta["videos"] == {"obs/pixels": {"file": "obs-pixels.mkv", "shape": [5, channels, 18, 32]}}
    assert (root / "ep00000003" / "obs-pixels.mkv").exists() and "obs/pixels" in meta["keys"]
    assert records.batch_size == (5,) and records["t"].tolist() == [0, 1, 2, 3, 4]
    expected = torch.cat([rec(3, t, channels)["obs", "pixels"] for t in range(5)])
    assert torch.equal(records["obs", "pixels"], expected)  # bit-exact, even for random noise


def test_invalidation_is_recorded_not_dropped(root):
    sink = EpisodeFileSink(str(root))
    for t in range(4):
        sink.write(rec(1, t))
    sink.invalidate(1, 2)
    sink.end_episode(EpisodeSummary(1, 3, 0.0, False, True, valid=False))
    sink.close()
    meta, _records = load_episode(root / "ep00000001")
    assert meta["records"] == 4 and not meta["valid"] and meta["invalid_from_t"] == 2


def test_low_free_disk_skips_episodes(root):
    sink = EpisodeFileSink(str(root), min_free_gb=1e9)  # never enough free space
    episode(sink, 1, 3)
    sink.close()
    assert not list(root.glob("ep*")) and sink.stats["skipped_episodes"] == 1


def test_retention_keeps_protected_and_recent_episodes(root):
    sink = EpisodeFileSink(str(root), keep_last=1)
    episode(sink, 1, 2)
    sink.flush()
    sink.max_disk = sum(f.stat().st_size for f in (root / "ep00000001").rglob("*") if f.is_file()) * 3.5  # 3 fit
    episode(sink, 2, 2, extra={"win": 1.0})
    episode(sink, 3, 2, tags=("eval",))
    episode(sink, 4, 2)
    episode(sink, 5, 2)
    sink.close()
    left = sorted(p.name for p in root.glob("ep*"))
    assert left == ["ep00000002", "ep00000003", "ep00000005"]  # win, eval, most recent
    assert json.loads((root / "ep00000005" / "meta.json").read_text())["records"] == 2


def test_protected_episodes_are_deleted_too_when_the_budget_needs_it(root):
    sink = EpisodeFileSink(str(root), keep_last=1)
    for eid in (1, 2, 3):
        episode(sink, eid, 2, tags=("eval",))
    sink.flush()
    sink.max_disk = sum(f.stat().st_size for f in (root / "ep00000003").rglob("*") if f.is_file()) * 1.5
    episode(sink, 4, 2, extra={"win": 1.0})
    sink.close()
    assert sorted(p.name for p in root.glob("ep*")) == ["ep00000004"]  # only the most recent fits
