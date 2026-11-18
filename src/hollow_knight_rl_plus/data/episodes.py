"""Episode files (spec 03 §4): every episode on disk, independent of what replay keeps.

One directory per episode::

    <root>/ep00000042/
        records/        TensorDict memmap of the episode's records (what the agent saw, did and got), [T], except
        obs-pixels.mkv  image keys (``video_keys``), stored as lossless H.264 video (bit-exact; ``video.py``)
        meta.json       schema version, summary, run metadata, validity, and each video's key and shape

``write`` only enqueues; a worker thread writes, so episode files never slow collection (03 §4.1). Retention keeps
the folder under ``max_disk_gb``; below ``min_free_gb`` of free disk, episodes are not written at all.
"""

from __future__ import annotations

import json
import logging
import queue
import shutil
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tensordict import TensorDict

from ..core import keys as K
from ..core.env import EpisodeSummary
from ..core.keys import Key, as_key, key_str
from . import video

log = logging.getLogger(__name__)
SCHEMA_VERSION = 2


class EpisodeFileSink:
    def __init__(
        self,
        root: str | None = None,
        output_dir: str | None = None,
        exclude: Sequence[Key] = (),
        video_keys: Sequence[Key] = ("obs/pixels",),
        max_disk_gb: float = 20.0,
        min_free_gb: float = 5.0,
        keep_tags: Sequence[str] = ("eval",),
        keep_extra: Sequence[str] = ("win",),
        keep_last: int = 50,
        run_meta: Mapping[str, Any] | None = None,
    ) -> None:
        base = root if root is not None else (str(Path(output_dir) / "episodes") if output_dir else "episodes")
        self.root = Path(base)
        self.exclude = [as_key(k) for k in exclude]
        self.video_keys = [as_key(k) for k in video_keys]
        self.max_disk, self.min_free = max_disk_gb * 2**30, min_free_gb * 2**30
        self.keep_tags, self.keep_extra, self.keep_last = set(keep_tags), list(keep_extra), int(keep_last)
        self.run_meta = dict(run_meta or {})
        self.stats = {"records": 0, "episodes": 0, "skipped_episodes": 0, "deleted_episodes": 0, "errors": 0}
        self._q: queue.Queue = queue.Queue()
        self._episodes: dict[int, list[TensorDict]] = {}  # worker-side records per open episode
        self._invalid_from: dict[int, int] = {}
        self._worker: threading.Thread | None = None
        self._low_disk = False

    # ---- collector side ---------------------------------------------------------------------------------

    def _start(self) -> None:
        if self._worker is None:
            self.root.mkdir(parents=True, exist_ok=True)
            self._worker = threading.Thread(target=self._run, name="hkrl-episode-files", daemon=True)
            self._worker.start()

    def write(self, record: TensorDict) -> None:
        self._start()
        rec = record.reshape(-1)[0].detach().cpu()
        for k in self.exclude:
            if k in rec.keys(include_nested=True):
                rec = rec.exclude(k)
        self._q.put(("record", rec))

    def end_episode(self, summary: EpisodeSummary) -> None:
        self._start()
        self._q.put(("end", summary))

    def invalidate(self, episode_id: int, t_from: int) -> None:
        self._start()
        self._q.put(("invalidate", (episode_id, t_from)))

    def flush(self) -> None:
        if self._worker is not None:
            self._q.join()

    def close(self) -> None:
        if self._worker is not None:
            self._q.put(("stop", None))
            self._q.join()
            self._worker.join(timeout=30)
            self._worker = None

    # ---- worker -----------------------------------------------------------------------------------------

    def _run(self) -> None:
        while True:
            kind, item = self._q.get()
            try:
                if kind == "stop":
                    return
                if kind == "record":
                    self._episodes.setdefault(int(item["episode_id"]), []).append(item)
                    self.stats["records"] += 1
                elif kind == "end":
                    self._end(item)
                elif kind == "invalidate":
                    eid, t_from = item
                    self._invalid_from[eid] = min(t_from, self._invalid_from.get(eid, t_from))
            except Exception as e:  # noqa: BLE001 - episode files must never stop training (03 §4.1)
                self.stats["errors"] += 1
                log.warning("episode file error: %s", e)
            finally:
                self._q.task_done()

    def _disk_ok(self) -> bool:
        free = shutil.disk_usage(self.root).free
        low = free < self.min_free
        if low and not self._low_disk:
            log.warning("episode files paused: %.1f GB free < min_free_gb", free / 2**30)
        self._low_disk = low
        return not low

    def _end(self, summary: EpisodeSummary) -> None:
        records = self._episodes.pop(summary.episode_id, [])
        invalid_from = summary.invalid_from_t
        marked = self._invalid_from.pop(summary.episode_id, None)
        if marked is not None:
            invalid_from = marked if invalid_from is None else min(invalid_from, marked)
        if not records:
            return
        if not self._disk_ok():
            self.stats["skipped_episodes"] += 1
            return
        d = self.root / f"ep{summary.episode_id:08d}"
        d.mkdir(parents=True, exist_ok=True)
        td = TensorDict.stack(records)
        videos = {}
        for k in self.video_keys:
            x = td.get(k, None)
            if x is not None and video.supported(x):
                name = key_str(k).replace("/", "-") + ".mkv"
                video.encode(x, d / name)
                videos[key_str(k)] = {"file": name, "shape": list(x.shape)}
                td = td.exclude(k)
        version = td.get(K.BEHAVIOR_POLICY_VERSION, None)
        td.memmap_(str(d / "records"))
        meta = {
            "schema_version": SCHEMA_VERSION,
            "episode_id": summary.episode_id,
            "written_at": time.time(),
            "length": summary.length,
            "records": len(records),
            "return": summary.return_,
            "terminated": summary.terminated,
            "truncated": summary.truncated,
            "valid": summary.valid and invalid_from is None,
            "invalid_from_t": invalid_from,
            "tags": list(summary.tags),
            "extra": {k: v for k, v in asdict(summary)["extra"].items() if isinstance(v, (int, float, str, bool))},
            "keys": sorted(key_str(k) for k in records[0].keys(include_nested=True, leaves_only=True)),
            "videos": videos,
            "policy_versions": None if version is None else [int(version.min()), int(version.max())],
            "run": self.run_meta,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        self.stats["episodes"] += 1
        self._retain()

    # ---- retention --------------------------------------------------------------------------------------

    def _protected(self, meta: dict) -> bool:
        if self.keep_tags & set(meta.get("tags", [])):
            return True
        return any(float(meta.get("extra", {}).get(k, 0) or 0) > 0 for k in self.keep_extra)

    def _retain(self) -> None:
        """While the folder is over ``max_disk_gb``, delete the oldest episodes outside the last ``keep_last``:
        unprotected ones first, then protected ones (eval, wins), so the budget always holds."""
        dirs = sorted(p for p in self.root.glob("ep*") if (p / "meta.json").exists())
        sizes = {p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) for p in dirs}
        total = sum(sizes.values())
        if total <= self.max_disk:
            return
        old = dirs[: -self.keep_last] if self.keep_last > 0 else dirs
        protected = {p for p in old if self._protected(json.loads((p / "meta.json").read_text()))}
        for p in [p for p in old if p not in protected] + [p for p in old if p in protected]:
            if total <= self.max_disk:
                break
            shutil.rmtree(p, ignore_errors=True)
            total -= sizes[p]
            self.stats["deleted_episodes"] += 1


def load_episode(path: str | Path) -> tuple[dict, TensorDict]:
    """``meta.json`` and the records of one episode directory, with video keys decoded back in."""
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text())
    td = TensorDict.load_memmap(str(p / "records"))
    for key, v in meta.get("videos", {}).items():
        td.set(as_key(key), video.decode(p / v["file"], tuple(v["shape"])))
    return meta, td
