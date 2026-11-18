"""Datasets: manifests over episode files (spec 03 §5), and the sources that sample them (03 §2).

A dataset is a list of episode directories chosen by filters over their ``meta.json`` (and, for policy versions,
their records). ``materialise`` loads the records, observations decoded from their lossless video, into a
``ReplayBuffer`` with the run's record spec, so every learning step reads offline data exactly as it reads replay.
Episodes recorded by any run or preset, or by the demo recorder, can feed any preset whose keys they hold.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from tensordict import TensorDict

from ..core import keys as K
from ..core.data import Buffer, SampleRequest
from ..core.keys import Key, as_key, is_under, key_str
from ..core.specs import Composite, Unbounded
from .episodes import load_episode
from .replay import AnchorSampler, ReplayBuffer
from .sources import window_spec

log = logging.getLogger(__name__)

Outcome = Literal["any", "win", "loss"]


@dataclass
class DatasetManifest:
    """Which episodes a dataset holds and how they were chosen."""

    roots: list[str]
    episodes: list[str]  # episode directories, in recording order
    filters: dict[str, Any]
    schema_versions: list[int]
    records: int  # records in the listed episodes (before policy-version filtering)
    skipped: dict[str, int] = field(default_factory=dict)  # episodes left out, by reason

    def to_dict(self) -> dict[str, Any]:
        return {
            "roots": self.roots,
            "episodes": self.episodes,
            "filters": self.filters,
            "schema_versions": self.schema_versions,
            "records": self.records,
            "skipped": self.skipped,
        }


def _episode_dirs(root: Path) -> list[Path]:
    """Episode directories under ``root``: the root itself, its ``ep*`` children, or a run's ``episodes/``."""
    if (root / "meta.json").exists():
        return [root]
    for base in (root, root / "episodes"):
        found = sorted(p for p in base.glob("ep*") if (p / "meta.json").exists())
        if found:
            return found
    return []


class EpisodeDataset:
    """Episode files under ``roots`` (episode folders, run directories or ``episodes/`` folders), filtered by:

    - ``tags``: keep episodes with any of these tags (e.g. ``[demo]``); ``exclude_tags``: drop any with these
      (default: ``eval``, so evaluation episodes are not training data unless asked for).
    - ``outcome``: ``win`` / ``loss`` by the episode's ``extra.win``; ``any`` keeps both.
    - ``valid_only``: drop invalid episodes; otherwise an episode's invalid tail is dropped and the rest kept.
    - ``scenario``: the fight recorded in ``meta.json`` (``run.scenario``): a scene name, or a mapping whose
      entries must all match (e.g. ``{scene: GG_Hornet_1, level: 0}``).
    - ``min_policy_version``: drop episodes collected before that version (read from the records).
    - ``max_episodes``: the most recent N after the other filters.
    """

    def __init__(
        self,
        roots: str | Path | Sequence[str | Path],
        tags: Sequence[str] | None = None,
        exclude_tags: Sequence[str] = ("eval",),
        outcome: Outcome = "any",
        valid_only: bool = True,
        scenario: str | Mapping[str, Any] | None = None,
        min_policy_version: int | None = None,
        max_episodes: int | None = None,
    ) -> None:
        if outcome not in ("any", "win", "loss"):
            raise ValueError(f"unknown outcome {outcome!r}; use any, win or loss")
        self.roots = [str(r) for r in ([roots] if isinstance(roots, (str, Path)) else roots)]
        self.tags = set(tags) if tags is not None else None
        self.exclude_tags = set(exclude_tags)
        self.outcome, self.valid_only, self.scenario = outcome, valid_only, scenario
        self.min_policy_version, self.max_episodes = min_policy_version, max_episodes
        self.manifest = self._scan()

    def _keep(self, meta: Mapping[str, Any]) -> str | None:
        """None to keep the episode, else the reason it is left out."""
        tags = set(meta.get("tags", []))
        if self.tags is not None and not tags & self.tags:
            return "tags"
        if tags & self.exclude_tags:
            return "exclude_tags"
        win = float((meta.get("extra") or {}).get("win", 0) or 0) > 0
        if self.outcome == "win" and not win or self.outcome == "loss" and win:
            return "outcome"
        if self.valid_only and not meta.get("valid", True):
            return "invalid"
        if self.scenario is not None:
            recorded = (meta.get("run") or {}).get("scenario") or {}
            want = {"scene": self.scenario} if isinstance(self.scenario, str) else dict(self.scenario)
            if not isinstance(recorded, Mapping) or any(recorded.get(k) != v for k, v in want.items()):
                return "scenario"
        return None

    def _scan(self) -> DatasetManifest:
        episodes: list[str] = []
        skipped: dict[str, int] = {}
        versions: set[int] = set()
        records = 0
        for root in self.roots:
            dirs = _episode_dirs(Path(root))
            if not dirs:
                raise FileNotFoundError(f"no episode files under {root!r}")
            for d in dirs:
                meta = json.loads((d / "meta.json").read_text())
                reason = self._keep(meta)
                if reason is not None:
                    skipped[reason] = skipped.get(reason, 0) + 1
                    continue
                episodes.append(str(d))
                versions.add(int(meta.get("schema_version", 0)))
                records += int(meta.get("records", 0))
        if self.max_episodes is not None and len(episodes) > self.max_episodes:
            skipped["max_episodes"] = len(episodes) - self.max_episodes
            episodes = episodes[-self.max_episodes :]
        filters = {
            "tags": sorted(self.tags) if self.tags is not None else None,
            "exclude_tags": sorted(self.exclude_tags),
            "outcome": self.outcome,
            "valid_only": self.valid_only,
            "scenario": self.scenario if isinstance(self.scenario, (str, type(None))) else dict(self.scenario),
            "min_policy_version": self.min_policy_version,
            "max_episodes": self.max_episodes,
        }
        return DatasetManifest(self.roots, episodes, filters, sorted(versions), records, skipped)

    def __len__(self) -> int:
        return len(self.manifest.episodes)

    def episodes(self, spec: Composite, fill_missing: Sequence[Key] = ()) -> list[TensorDict]:
        """Each kept episode's records as ``spec`` (extra keys dropped; ``fill_missing`` keys absent from the
        files filled with zeros, any other missing key is an error), invalid tails cut off."""
        fill = [as_key(k) for k in fill_missing]
        want = [k for k, _ in spec.leaves()]
        out = []
        for d in self.manifest.episodes:
            meta, td = load_episode(d)
            have = {as_key(k) for k in td.keys(include_nested=True, leaves_only=True)}
            missing = [k for k in want if k not in have]
            unfillable = [key_str(k) for k in missing if not any(is_under(k, f) for f in fill)]
            if unfillable:
                raise KeyError(
                    f"episode {d} lacks {unfillable}, which the run's records hold; record them, or set fill_missing "
                    "for keys that may be zeros (e.g. behaviour keys of a selector the recording run did not use)"
                )
            records = spec.zero((td.batch_size[0],))
            for k in want:
                if k in have:
                    records.set(k, td.get(k).to(spec[k].dtype))
            if (
                self.min_policy_version is not None
                and K.BEHAVIOR_POLICY_VERSION in have
                and int(td.get(K.BEHAVIOR_POLICY_VERSION).max()) < self.min_policy_version
            ):
                continue
            cut = meta.get("invalid_from_t")
            if cut is not None:
                records = records[: int(cut)]
            if records.batch_size[0]:
                out.append(records)
        return out

    def materialise(
        self,
        spec: Composite,
        capacity: int | None = None,
        storage: Literal["memory", "memmap"] = "memory",
        sampler: AnchorSampler | None = None,
        seed: int | None = None,
        fill_missing: Sequence[Key] = (),
    ) -> ReplayBuffer:
        """A replay buffer holding the dataset's records as ``spec`` (03 §5). Episode ids are renumbered so
        episodes from different runs never share one."""
        episodes = self.episodes(spec, fill_missing)
        if not episodes:
            raise ValueError(f"the dataset has no episodes after filtering (skipped: {self.manifest.skipped})")
        n = sum(e.batch_size[0] for e in episodes)
        buffer = ReplayBuffer(spec, capacity or n, storage=storage, sampler=sampler, seed=seed)
        for i, e in enumerate(episodes):
            e.set(K.EPISODE_ID, torch.full_like(e.get(K.EPISODE_ID), i))
            buffer.extend(e)
        log.info("dataset: %d episodes, %d records from %s", len(episodes), n, self.roots)
        return buffer


class DatasetSource:
    """Samples windows from an episode dataset, read-only (03 §2): offline learning, demonstrations.

    The data is loaded once at construction into a replay buffer with the run's stored record spec; priorities,
    if the sampler uses them, change only inside that copy. Filters are ``EpisodeDataset``'s.
    """

    def __init__(
        self,
        roots: str | Sequence[str],
        record_spec: Composite,
        sampler: AnchorSampler | None = None,
        storage: Literal["memory", "memmap"] = "memory",
        fill_missing: Sequence[Key] = (),
        seed: int | None = None,
        tags: Sequence[str] | None = None,
        exclude_tags: Sequence[str] = ("eval",),
        outcome: Outcome = "any",
        valid_only: bool = True,
        scenario: str | Mapping[str, Any] | None = None,
        min_policy_version: int | None = None,
        max_episodes: int | None = None,
    ) -> None:
        self.dataset = EpisodeDataset(
            roots, tags, exclude_tags, outcome, valid_only, scenario, min_policy_version, max_episodes
        )
        self.buffer: Buffer = self.dataset.materialise(
            record_spec, storage=storage, sampler=sampler, seed=seed, fill_missing=fill_missing
        )
        self.spec = window_spec(record_spec)

    @classmethod
    def describe(cls, cfg: Any, env_spec: Composite, sources: Mapping[str, Composite]) -> Composite:
        return window_spec(env_spec)

    def sample(self, request: SampleRequest) -> TensorDict:
        return self.buffer.sample(request)

    def feedback(self, batch: TensorDict) -> None:
        self.buffer.update(batch.get(K.INFO_INDEX), priority=batch.get(K.INFO_PRIORITY))


INFO_SOURCE = (*K.INFO, "source")


class MixtureSource:
    """Samples each batch from several sources in fixed proportions (03 §2): demonstrations with replay, an offline
    dataset with online replay (RLPD-style). ``sources`` maps names to built sources; ``weights`` to their shares
    (normalised). Rows are tagged ``info/source`` (the source's position in ``sources``) so feedback, such as
    priority updates, goes back to the source each row came from."""

    def __init__(self, sources: Mapping[str, Any], weights: Mapping[str, float] | None = None) -> None:
        if not sources:
            raise ValueError("MixtureSource needs at least one source")
        self.sources = dict(sources)
        w = {n: float((weights or {}).get(n, 1.0)) for n in self.sources}
        if any(v < 0 for v in w.values()) or sum(w.values()) <= 0:
            raise ValueError(f"weights must be non-negative with a positive sum, got {w}")
        total = sum(w.values())
        self.weights = {n: v / total for n, v in w.items()}
        specs = {n: s.spec for n, s in self.sources.items()}
        first = next(iter(specs.values()))
        for n, s in specs.items():
            if s != first:
                diff = sorted(key_str(k) for k in set(dict(s.leaves())) ^ set(dict(first.leaves())))
                raise ValueError(f"source {n!r} samples a different spec than the others (keys differing: {diff})")
        self.spec = first.set(INFO_SOURCE, Unbounded((), torch.int64))

    @classmethod
    def describe(cls, cfg: Any, env_spec: Composite, sources: Mapping[str, Composite]) -> Composite:
        return window_spec(env_spec).set(INFO_SOURCE, Unbounded((), torch.int64))

    def split(self, batch_size: int) -> dict[str, int]:
        """Rows per source: proportional, largest remainders first, so the parts always sum to ``batch_size``."""
        raw = {n: w * batch_size for n, w in self.weights.items()}
        out = {n: int(v) for n, v in raw.items()}
        for n in sorted(raw, key=lambda n: raw[n] - out[n], reverse=True)[: batch_size - sum(out.values())]:
            out[n] += 1
        return out

    def sample(self, request: SampleRequest) -> TensorDict:
        parts = []
        self._rows: list[tuple[str, int, int]] = []  # (source, first row, end row) of the last batch
        start = 0
        for i, (name, n) in enumerate(self.split(request.batch_size).items()):
            if n == 0:
                continue
            sub = SampleRequest(
                n, request.window, request.past, request.future, request.keys, request.device, request.counters
            )
            td = self.sources[name].sample(sub)
            td.set(INFO_SOURCE, torch.full(td.batch_size, i, dtype=torch.int64, device=td.device))
            parts.append(td)
            self._rows.append((name, start, start + n))
            start += n
        return TensorDict.cat(parts)

    def feedback(self, batch: TensorDict) -> None:
        """Feedback for the last sampled batch (rows in sampling order), split back to each row's source."""
        rows = getattr(self, "_rows", [])
        if not rows or batch.batch_size[0] != rows[-1][2]:
            raise ValueError("MixtureSource.feedback expects the rows of the last sampled batch")
        for name, a, b in rows:
            source = self.sources[name]
            if hasattr(source, "feedback"):
                source.feedback(batch[a:b])
