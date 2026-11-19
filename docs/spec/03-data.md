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
| Buffer | `buffer._target_` | `ReplayBuffer(spec, capacity, storage, sampler, seed)` (default); any `Buffer` takes its place, given the stored spec, the run's seed and the built `sampler` when it takes them |
| Storage | `buffer.storage` | torchrl `LazyTensorStorage` (RAM), `LazyMemmapStorage` (disk) |
| Writer | (built into `ReplayBuffer`) | ring; append-only and immutable (datasets) when needed |
| Sampler | `buffer.sampler` | `AnchorSampler(prioritized, alpha, beta, eps)`: uniform or prioritized anchors over a sum tree (`ops/sum_tree.py`); on-policy epochs read whole rollouts instead (`RolloutSource.snapshot`, 05 §4.1) |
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
| `ImaginationSource(buffer, model, feature, horizon, …)` | M4: the policy acting inside the world model from posterior states of replay windows; `[B, horizon + 1]` rows with record alignment, tagged `info/imagined`, continuation probability in `info/continue`. `feature` (the core's feature size) is in config because the spec is described before the model exists (07 §2) |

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

- One directory per episode: a TensorDict memmap of its records (the agent's actions, rewards and signals), the observations it saw as **lossless video** (H.264 `-qp 0`, bit-exact; grayscale or RGB; `video_keys`, default `obs/pixels`), plus `meta.json`. Measured in M2: 2.6x smaller than raw for 160x90 grayscale, 3x for 640x360 RGB, against 1.5x and 2.7x for lossless WebP per frame; and any video player can show an episode. There is no separate frame archive at a higher resolution: to understand an episode, what the agent saw is what matters, and full frames cost about 25 times the disk (M2: 38 GB in 2.5 h).
- `meta.json`: `schema_version`, run id, scenario id and calibration version, codec and its config, input backend, clock settings, policy version range, git commit, resolved-config hash, outcome summary.

### 4.1 Resource budget

Episode files must never slow the collection loop. `EpisodeFileSink.write` only enqueues; disk writes run on a separate worker.

| Setting | Meaning |
|---|---|
| `max_disk_gb` | Budget for the episode folder. Over it, the oldest episodes outside the last `keep_last` are deleted: unprotected ones first, then protected ones, so the budget always holds |
| `keep_tags`, `keep_extra`, `keep_last` | Protected episodes (e.g. eval, wins) and the most recent N, deleted last or never |
| `min_free_gb` | Below this free disk space, episodes are not written (counted as skipped) and a warning is logged |
| On write error | The error is counted and logged, training continues |

## 5. Datasets

```python
class Dataset(Protocol):
    manifest: DatasetManifest            # episode list, filters used, schema versions
    def materialise(self, obs_pipeline: ObsPipeline, keys: tuple[Key, ...], storage: StorageConfig) -> Buffer: ...
```

A dataset is a manifest over episode files. `materialise` loads the stored records; an obs pipeline can only derive from the stored observations (e.g. a smaller size or a crop), not add detail they lack. Filters (scenario, outcome, `valid`, policy version, demo vs agent) are manifest fields. Optional Minari export.

## 6. Demonstrations

A `DemoRecorder` (`hkrl record`) runs the env in its human input mode: the helper mod injects nothing and reports which inputs the game read as pressed in every frame (read from the game's own input layer, so keyboard and pad alike; M3 chose this over OS-level polling). Records hold them as `input/*`, and the recorder sets each record's `action/*` from the inputs of the tick after it via `ActionCodec.encode`, after the codec's cleaning rules (e.g. left and right in one tick keep the newly pressed one; up or down with nothing that uses a direction is dropped). Rows the codec cannot represent keep their inputs but get the placeholder action and `mask/valid_action = False`. Episode files are tagged `demo`. Because raw inputs are stored and codecs can be swapped at dataset load time, demos recorded once can feed any codec that can encode them.
