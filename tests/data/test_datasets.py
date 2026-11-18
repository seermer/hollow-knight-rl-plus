"""Datasets over episode files, dataset and mixture sources, and offline learning from a previous run's episodes."""

from pathlib import Path

import pytest
import torch

from hollow_knight_rl_plus import plugins
from hollow_knight_rl_plus.cli import compose
from hollow_knight_rl_plus.core import keys as K
from hollow_knight_rl_plus.core.data import SampleRequest
from hollow_knight_rl_plus.core.env import EpisodeSummary
from hollow_knight_rl_plus.core.specs import Unbounded
from hollow_knight_rl_plus.data.datasets import INFO_SOURCE, DatasetSource, EpisodeDataset, MixtureSource
from hollow_knight_rl_plus.data.episodes import EpisodeFileSink
from hollow_knight_rl_plus.data.replay import ReplayBuffer
from hollow_knight_rl_plus.data.sources import BufferSource
from hollow_knight_rl_plus.runners.build import build_run
from tests.helpers import RECORD, synthetic_episode

SPEC = RECORD.set(K.BEHAVIOR_POLICY_VERSION, Unbounded((), torch.int64))


def write_episodes(root: Path, specs: list[dict]) -> list:
    """Episodes through the real sink; each spec: length, tags, win, invalid_from, version."""
    sink = EpisodeFileSink(root=str(root), keep_last=100, min_free_gb=0.0)
    written = []
    for eid, s in enumerate(specs):
        ep = synthetic_episode(eid, s.get("length", 5), torch.Generator().manual_seed(eid))
        ep.set(K.BEHAVIOR_POLICY_VERSION, torch.full(ep.batch_size, s.get("version", 0)))
        for t in range(ep.batch_size[0]):
            sink.write(ep[t : t + 1])
        sink.end_episode(
            EpisodeSummary(
                episode_id=eid,
                length=ep.batch_size[0] - 1,
                return_=float(ep["reward"].sum()),
                terminated=True,
                truncated=False,
                valid=True,
                invalid_from_t=s.get("invalid_from"),
                tags=tuple(s.get("tags", ())),
                extra={"win": float(s.get("win", 0))},
            )
        )
        written.append(ep)
    sink.close()
    return written


def test_filters_and_bit_exact_materialise(tmp_path):
    eps = write_episodes(
        tmp_path,
        [
            {"length": 4},
            {"length": 6, "win": 1},
            {"length": 3, "tags": ["eval"]},
            {"length": 5, "tags": ["demo"], "win": 1},
            {"length": 7, "invalid_from": 3},
            {"length": 4, "version": 5},
        ],
    )
    assert len(EpisodeDataset(tmp_path)) == 4  # eval excluded by default, the invalid one dropped
    assert EpisodeDataset(tmp_path).manifest.skipped == {"exclude_tags": 1, "invalid": 1}
    assert len(EpisodeDataset(tmp_path, outcome="win")) == 2
    assert len(EpisodeDataset(tmp_path, tags=["demo"])) == 1
    assert len(EpisodeDataset(tmp_path, exclude_tags=())) == 5
    assert len(EpisodeDataset(tmp_path, max_episodes=2)) == 2
    assert len(EpisodeDataset(tmp_path, min_policy_version=1).episodes(SPEC)) == 1

    kept = EpisodeDataset(tmp_path, valid_only=False)  # the invalid episode keeps its valid head
    loaded = kept.episodes(SPEC)
    assert [e.batch_size[0] for e in loaded] == [5, 7, 6, 3, 5]
    for got, want in zip(loaded, [eps[0], eps[1], eps[3], eps[4][:3], eps[5]], strict=True):
        assert torch.equal(got["obs", "pixels"], want["obs", "pixels"])  # through lossless video
        assert torch.equal(got["action", "index"], want["action", "index"])
        assert torch.equal(got["reward"], want["reward"])

    buffer = kept.materialise(SPEC)
    assert len(buffer) == 26
    ids = buffer.contents()[0]["episode_id"]
    assert ids.unique().tolist() == [0, 1, 2, 3, 4]  # renumbered: runs may reuse ids


def test_missing_keys_are_an_error_unless_filled(tmp_path):
    write_episodes(tmp_path, [{"length": 3}])
    wider = SPEC.set(K.BEHAVIOR_LOG_PROB, Unbounded())
    with pytest.raises(KeyError, match="behavior/log_prob"):
        EpisodeDataset(tmp_path).episodes(wider)
    (ep,) = EpisodeDataset(tmp_path).episodes(wider, fill_missing=["behavior"])
    assert (ep["behavior", "log_prob"] == 0).all()


def test_dataset_and_mixture_sources(tmp_path):
    write_episodes(tmp_path, [{"length": 8}, {"length": 8}])
    demo = DatasetSource(str(tmp_path), SPEC, seed=0)
    replay = ReplayBuffer(SPEC, 100, seed=0)
    replay.extend(
        synthetic_episode(7, 8, torch.Generator().manual_seed(9)).update(
            {K.BEHAVIOR_POLICY_VERSION: torch.zeros(9, dtype=torch.int64)}
        )
    )
    mix = MixtureSource({"demo": demo, "replay": BufferSource(replay)}, {"demo": 1, "replay": 3})
    assert mix.split(10) == {"demo": 3, "replay": 7} and sum(mix.split(7).values()) == 7
    assert mix.spec == MixtureSource.describe({}, SPEC, {})
    batch = mix.sample(SampleRequest(8, window=3, past=1, future=1))
    assert batch.batch_size == (8, 3)
    assert batch.get(INFO_SOURCE)[:, 0].tolist() == [0, 0, 1, 1, 1, 1, 1, 1]

    seen = {}
    demo.feedback = lambda b: seen.setdefault("demo", b.batch_size[0])
    mix.sources["replay"].feedback = lambda b: seen.setdefault("replay", b.batch_size[0])
    mix.feedback(batch.select(K.INFO_INDEX))  # e.g. UpdatePriorities sends only index and priority
    assert seen == {"demo": 2, "replay": 6}
    with pytest.raises(ValueError, match="different spec"):
        MixtureSource({"a": demo, "b": BufferSource(ReplayBuffer(RECORD, 10))})


SMALL = ["env.size=36", "buffer.capacity=2000", "run.device=cpu"]


def test_offline_learning_from_a_previous_runs_episodes(tmp_path):
    """Episodes written by one run feed another run's offline phase, alone and mixed with online replay."""
    first = build_run(
        compose([*SMALL, "schedule=tiny", "+sinks.episodes={_target_:EpisodeFileSink,min_free_gb:0}"]),
        plugins.registry(),
        device="cpu",
        output_dir=str(tmp_path / "run1"),
    )
    first.runner.run(first.schedule)
    episodes = sorted((tmp_path / "run1" / "episodes").glob("ep*"))
    assert episodes
    meta = (episodes[0] / "meta.json").read_text()
    assert '"git_commit"' in meta and '"config_hash"' in meta and '"policy_versions"' in meta

    root = str(tmp_path / "run1").replace("\\", "/")
    offline = build_run(
        compose(
            [
                *SMALL,
                "schedule=offline_tiny",
                "~algo.programs.main.source",
                f"+algo.programs.main.source={{_target_:DatasetSource,roots:['{root}']}}",
            ]
        ),
        plugins.registry(),
        device="cpu",
    )
    report = offline.runner.run(offline.schedule)
    assert offline.runner.counters.updates["main"] == 20 and offline.runner.counters.env_steps == 12  # eval only
    assert "eval/return_mean" in report.metrics

    mixed = build_run(
        compose(
            [
                *SMALL,
                "schedule=tiny",
                "~algo.programs.main.source",
                (
                    "+algo.programs.main.source={_target_:MixtureSource,"
                    f"sources:{{data:{{_target_:DatasetSource,roots:['{root}']}},replay:{{_target_:BufferSource}}}},"
                    "weights:{data:1,replay:1}}"
                ),
            ]
        ),
        plugins.registry(),
        device="cpu",
    )
    mixed.runner.run(mixed.schedule)
    assert mixed.runner.counters.updates["main"] >= 2
