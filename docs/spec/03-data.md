# 03 — Data

## 1. Buffer facade

Our own interface; the v1 implementation composes `torchrl.data` storages, writers and samplers. The protocols in this document (`Buffer`, `SampleRequest`, `DataSource`, `RolloutSource`, `StepSink`) live in `core/`; implementations live in `data/` (09 §1.1). Collector and learner use only these methods, which keeps a future process-proxy (async driver) a drop-in.

```python
class Buffer(Protocol):
    spec: Composite
    def extend(self, records: TensorDict) -> Tensor: ...        # returns storage indices
    def sample(self, request: SampleRequest) -> TensorDict: ... # [B, T] window batch
    def update(self, index: Tensor, **fields: Tensor) -> None: ...  # priorities and other per-item metadata
    def __len__(self) -> int: ...
    def clear(self) -> None: ...
    def state_dict(self) -> dict: ...; def load_state_dict(self, sd: dict) -> None: ...

@dataclass
class SampleRequest:
    batch_size: int
    window: int                      # T = past + L + future, derived by the validator (01 §5)
    past: int = 0                    # records before the anchor (first trained position); padded at episode edges
    future: int = 0
    keys: tuple[Key, ...] | None = None   # load only what the pipeline requires
    device: torch.device | None = None
```

| Part | Config path | v1 implementation |
|---|---|---|
| Storage | `buffer.storage` | torchrl `LazyTensorStorage` (RAM), `LazyMemmapStorage` (disk) |
| Writer | (built into `ReplayBuffer`) | ring; append-only and immutable (datasets) when needed |
| Sampler | `buffer.sampler` | `AnchorSampler(prioritized, alpha, beta, eps)`: uniform or prioritized anchors over a sum tree (`ops/sum_tree.py`); without replacement (on-policy epochs) in M3 |
| Clearing | `buffer.clear_on` | `never` / `after_update` (on-policy) |

**Anchored windows.** A sample is anchored at a record: its first trained position. The window spans `past` records before it and `L − 1 + future` after it. Element `d` is a real record (`mask/observed = True`) only if it belongs to the anchor's episode at `t_anchor + d`. This one rule covers both edges of an episode, unwritten storage, and records the ring has overwritten. Every other element is padding: a copy of the anchor record that steps mask through `mask/observed` (01 §4.2–4.3). Windows are therefore always padded at episode edges, never cut short, so `[B, T]` is fixed and positions next to an episode's start or end are sampled like any other. In particular, the terminal transitions are sampled even with a long n-step margin.

- **Anchors** are records with `valid`, a real action (`mask/valid_action`), and not `time/stale`. The sampler never draws any other record, and `Buffer.update(index, valid=…)` changes eligibility immediately (03 §3.1).
- **Priorities** belong to the anchor (the trained position), not to the window start. New records enter at the maximum priority seen. A trained position that cannot contribute to a loss (masked: an abandoned episode's tail, missing context) receives the batch's mean priority, so it is neither starved nor kept at the maximum. β is a constant or a schedule over counters; `SampleRequest.counters` carries the counters to the sampler. Importance weights are `(N·P)^−β`, normalised by the batch maximum and broadcast over the window as `info/priority_weight`.
- `info/index` holds the storage index of every element, or `−1` for padding. `update` ignores `−1`, so priority steps can pass the whole `[B, T]` index.
- **Why not torchrl's slice samplers** (checked against torchrl 0.15): they prioritise a slice by its start record, cannot start a slice before an episode, and never sample positions within `T` of an episode's end. With n-step targets those positions hold the terminal transitions.

Windows on frames are cheap because frames are stored once per step (no stacking in storage). Multi-env collection that interleaves records will need a per-env slot index; the identity check above already rejects interleaved neighbours as padding.

## 2. Data sources

The learner never touches a buffer directly; each program samples from a `DataSource`.

```python
class DataSource(Protocol):
    spec: Composite                     # equals describe(cfg, …) (07 §2)
    @classmethod
    def describe(cls, cfg, env_spec: Composite, sources: Mapping[str, Composite]) -> Composite: ...   # pure, from config
    def sample(self, request: SampleRequest, ctx: LearnerContext) -> TensorDict: ...
    def feedback(self, batch: TensorDict) -> None: ...   # optional; priority updates: info/index (−1 = skip) + info/priority
```

| Source | Use |
|---|---|
| `BufferSource(buffer)` | Standard replay and on-policy rollouts |
| `MixtureSource({name: (source, weight)})` | Demos + replay, offline dataset + online replay (RLPD-style); tags rows with `info/source` |
| `DatasetSource(dataset)` | Offline; read-only memmap |
| `ImaginationSource(model, policy, start_from: DataSource, horizon)` | Later: model-based rollouts in latent space; rows tagged `info/imagined` |

## 3. Sinks

The collector pushes every step record to all configured sinks (`run.sinks.<name>`).

```python
class StepSink(Protocol):
    def write(self, record: TensorDict) -> None: ...
    def end_episode(self, summary: EpisodeSummary) -> None: ...
    def flush(self) -> None: ...; def close(self) -> None: ...
```

v1 sinks: `BufferSink` (into a `Buffer`), `EpisodeFileSink`, `MetricsSink`. The async driver later adds a `QueueSink` that forwards records to the learner process; the collector does not change.

```python
class StepSink(Protocol):            # addition to the methods above
    def invalidate(self, episode_id: int, t_from: int) -> None: ...   # retroactive invalidation (01 §4.4)
```

### 3.1 Publication and invalidation

`BufferSink.commit` decides when records become sampleable:

| Mode | Behaviour | When to use |
|---|---|---|
| `episode` (default) | Records are staged in the sink and appended at `end_episode`. An invalidated interval is dropped before commit; if the whole episode is invalid it never enters replay | Learning between episodes (the usual HK setup) |
| `step` | Records are appended immediately. `invalidate` calls `Buffer.update(indices, valid=False)` for the interval; samplers exclude those positions from then on | Learning within episodes (`every_k_steps`, async) |

Updates already computed from records invalidated later are not undone; the collector counts them (`metric/invalidated_after_use`) so the effect is visible. `EpisodeFileSink` always keeps the episode and records the interval in `meta.json` (`valid`, `invalid_from_t`), so datasets can filter it (§5).

## 4. Episode files

Written by `EpisodeFileSink` (enabled by default), independent of what the algorithm keeps in its buffer.

- One directory per episode: frames at an **archive resolution** (config; higher than any training resolution), plus a TensorDict memmap of all non-frame keys, plus `meta.json`.
- `meta.json`: `schema_version`, run id, scenario id and calibration version, codec and its config, input backend, clock settings, policy version range, git commit, resolved-config hash, outcome summary.
- Frames stored losslessly (PNG/lossless video, config) or as uint8 memmap; the choice is behind an `FrameArchive` interface.

### 4.1 Resource budget

Archiving must never slow the collection loop. `EpisodeFileSink.write` only enqueues; encoding and disk writes run on a separate worker (thread or process).

| Setting | Meaning |
|---|---|
| `queue.max_records`, `queue.max_bytes` | Bound on staged, unwritten data |
| `on_full` | `drop_frames` (default: keep non-frame keys, drop archive frames for those records, record the gap), `downscale` (fall back to training resolution), `block` (only allowed when the clock is `step_locked` or the env is not real-time; build error otherwise) |
| `retention` | `max_disk_gb` for the archive, `keep` rules (e.g. eval episodes, demos, wins, last N), and what is deleted first when over budget |
| `min_free_gb` | Below this free space, frame archiving is suspended (non-frame keys still written) and an `archive_degraded` event is emitted |
| On write error | The episode's archive is marked incomplete, an event is emitted, training continues |

`meta.json` records `archive_complete` and the list of frame gaps, so datasets can skip or accept partial episodes. Queue depth, drops and write throughput are logged under `env/archive/*`.

## 5. Datasets

```python
class Dataset(Protocol):
    manifest: DatasetManifest            # episode list, filters used, schema versions
    def materialise(self, obs_pipeline: ObsPipeline, keys: tuple[Key, ...], storage: StorageConfig) -> Buffer: ...
```

A dataset is a manifest over episode files. `materialise` re-runs the configured `ObsPipeline` on archived frames, so a dataset can be used at any resolution or crop. Episodes with frame gaps are materialised with every record and its original `t`; records without a frame get `mask/frame = False` and a placeholder observation, and the masking rule of 01 §4.3 keeps any computation that would need them out of losses. A manifest filter (`max_gap_fraction`) can exclude heavily degraded episodes instead. Filters (scenario, outcome, `valid`, policy version, demo vs agent) are manifest fields. Optional Minari export.

## 6. Demonstrations

A `DemoRecorder` runs `FrameSource` + signal sources (and the mod connection, if enabled) + a passive input listener (gamepad or keyboard state polling; it never injects) at the same clock, writes episode files with `input/*` filled from the human's inputs, and sets `action/*` via `ActionCodec.encode` (rows that the codec cannot represent are flagged). Because codecs can be swapped at dataset load time, demos recorded once can feed any codec that can encode them.
