# 06 — Orchestration

## 1. Roles

```
             Runner ── executes Schedule (phases) through a Driver, emits events
             /                                                    \
     Collector                                                  Learner
  env + actor → StepSinks                          Algorithm.update(budget)
        ▲          │ (BufferSink, EpisodeFileSink, …)       │
        │          ▼                                        │
        └──── WeightSync ◄──────────────────────────────────┘
                    shared: Counters
```

Collector and learner never call each other. Their only channels are `StepSink`s, `WeightSync` and `Counters` (00 §4). That is what lets a different driver run them concurrently later.

## 2. Collector

```python
class Collector(Protocol):
    def collect(self, until: CollectTarget) -> CollectReport: ...   # steps, episodes, or "finish current episode"
    def pause(self) -> None: ...; def resume(self) -> None: ...      # stops deciding, releases inputs, stops the clock (02 §2.2)
    def park(self) -> None: ...                                       # pause + ResetProcedure.park(); required before learning between episodes
    def set_actor_mode(self, mode: Literal["train", "eval"]) -> None: ...
```

Episodes never span phases: when a phase ends, the driver has the collector abandon an open episode (records kept, no final record; the sinks that received it are told), because the next phase may use another mode, selector or sinks. Episode ids are issued by `Counters`, so they stay unique across collectors and resumes. After every env step the collector checks `env.health()`.

It owns the env adapter and the actor, assigns `episode_id`/`t`, polls `WeightSync` at the points the sync policy allows, and writes step records to all sinks. It handles env health (watchdog results) by ending the episode as `truncated` with an invalid final record and by reporting the invalid interval to its sinks (01 §4.4, 03 §3.1).

## 3. Learner

```python
class Learner(Protocol):
    def update(self, budget: UpdateBudget) -> UpdateReport: ...   # delegates to Algorithm
    def publish_weights(self) -> None: ...                         # WeightSync.publish
```

## 4. Schedule and phases

A schedule is data: a list of phases. A phase states *targets*, not call sequences, so drivers are free in how they realise them.

```python
@dataclass
class Phase:
    name: str
    collect: CollectSpec | None          # actor mode, selector override, what counts as done
    learn: LearnSpec | None              # which programs; update ratio or budget; when allowed
    until: Condition                     # counters-based: env_steps ≥ N, updates ≥ M, wall-clock, metric threshold
    on_enter: list[str] = ...            # v1: "clear_buffer"; offline -> online uses a dataset program instead of "load_dataset"
    repeat: int | None = None

@dataclass
class LearnSpec:
    programs: list[str] | Literal["all"]
    ratio: float | None                  # updates per env step (replay ratio), realised by the driver
    per_trigger: int | None              # or a fixed number of updates per trigger
    trigger: Literal["episode_end", "every_k_steps", "continuous", "now"]
    max_wall_s: float | None             # cap on learner time per trigger (keeps menus short)
    when: Condition | None = None        # gate checked at each trigger; e.g. {since_update.main: 2048} for a PPO rollout
```

Phase templates in `conf/schedule/` (values are per run):

| Template | Collect | Learn |
|---|---|---|
| `warmup` | random or scripted selector | none |
| `episode_boundary` | full episodes, frozen weights | at `episode_end`, with `ratio` over the steps just collected |
| `rollout` | full episodes, frozen weights | at `episode_end` once `when: {since_update.<program>: N}` holds (on-policy rollouts of at least N steps) |
| `sync_ratio` | k steps | `every_k_steps`, must fit in the tick budget (driver warns on overruns) |
| `offline` | none | `now`, until update count |
| `eval` | greedy / eval selector, N episodes, sinks tagged eval | none |
| `continuous` | always | `continuous` — only valid with `AsyncDriver`; build fails on `SyncDriver` |

The builder checks what every driver shares: known `trigger` and `collect.mode` names, and `learn.programs` that exist in `algo.programs`; each driver then checks which triggers it can run. Realisation details (SyncDriver, M1): `trigger: episode_end` needs a collect target that ends at an episode end (`episodes`, or `steps` with `finish_episode`), so the env is never parked mid-episode; `trigger: now` learns without collecting and needs `per_trigger`; fractional `ratio × steps` carries over to the next trigger; weights are published once `actor.publish_every` updates have run since the last publish (the `EveryKUpdates` policy). Every phase that collects reports `<phase>/return_mean` and `<phase>/episodes` over all its episodes, so an `eval` phase yields `eval/return_mean`.

A run is a sequence of phases, e.g. `[warmup, episode_boundary(repeat, interleaved with eval every N)]` or `[offline(demo), episode_boundary]`. `Schedule` is itself a protocol, so an adaptive schedule (curriculum across scenarios, eval-triggered changes) can replace the list.

## 5. Drivers

```python
class Driver(Protocol):
    def run(self, schedule: Schedule, collector: Collector, learner: Learner, events: EventBus) -> RunReport: ...
```

| Driver | Phase | How it realises learn triggers |
|---|---|---|
| `SyncDriver` | v1 | Same process and thread. `episode_end`: park the collector (02 §2.2: game paused by the mod, or driven into the scenario's verified park state), run updates within `max_wall_s`, publish weights, then reset. A schedule that learns between episodes on a scenario with `can_park = false` fails to build. `every_k_steps`: with a `realtime` clock, updates must fit inside the tick and overruns are recorded; with a `step_locked` clock (08 §4.4) the game is paused, so there is no tick budget |
| `AsyncDriver` | M4 | Learner in its own (spawned) process, rebuilt from the run config; buffer sinks replaced by `QueueSink`s that ship records in batches, `WeightSync` by `SharedWeightSync` (shared memory); update counts and metrics come back as reports. A phase may run `ratio × steps` updates (or `per_trigger` per collected chunk; `continuous` without either: as many as it can), the collector waits when the learner is `max_lag_updates` behind, and a phase ends only after its updates are done (an unlimited `continuous` budget ends with the phase). Learning never parks the env. On-policy programs (`RolloutSource`) are refused. Chosen with `driver: {_target_: AsyncDriver}` |

GPU sharing: both drivers expose `learner_device_priority` and a cap on learner GPU time, because the game, capture, actor and learner share one GPU and the PC stays in use (00 §1).

## 6. Events

Events: `run_start/end`, `run_failed` (the run raised, Ctrl+C included; emitted before the error propagates), `phase_start/end`, `episode_start/end`, `episode_invalidated`, `step` (sampled; not every step by default), `update_start/end`, `weights_published`, `eval_end`, `checkpoint`, `env_unhealthy`, `input_failure` (02 §2.1), `mod_recovery` (08 §6), `kill_switch`. The set is open: plugins may emit their own kinds, prefixed with the plugin name.

```python
class EventHook(Protocol):
    def __call__(self, event: Event) -> None: ...
```

Logging, checkpointing, video, evaluation summaries and user hooks are all `EventHook`s configured under `hooks.<name>` (`run.yaml` defaults: `log` (`MetricsLogger`), `tensorboard`, `checkpoint`, 07 §4). Add one with `hooks.<name>: {_target_: ...}` in an experiment file, remove one with `hooks.<name>: null`. A hook's constructor may take `output_dir` (the run directory, None in library use) and `run` (the built run, read-only); the CLI passes both when the config does not set them, and each hook decides what to do without a directory (the logger only prints; the dashboard and checkpoints stay off). Hooks depend only on event kinds and their payloads, never on program or step names. Hooks never mutate learner state; changes to training go through steps or schedules.

## 7. Evaluation

Evaluation is a phase (`eval` template) with its own selector and sinks. Its report always includes: outcome (win/loss/timeout), fight duration, damage taken, damage dealt by the configured signal, actions histogram, latency stats, and a video path. Metrics are computed by `EpisodeMetric` plugins over episode records, so new metrics apply to old episode files too.

## 8. Supporting types

Defined in `core/` because collector, learner, schedules and hooks all use them. Fields listed here are contractual; implementations may add more.

```python
class Counters(Protocol):                 # shared between collector and learner; monotonic
    env_steps: int
    episodes: int
    updates: Mapping[str, int]            # per program
    since_update: Mapping[str, int]       # env steps collected since each program's last update call
    phase: str
    phase_index: int
    wall_s: float
    phase_env_steps: int                  # since the current phase started (snapshot only)
    phase_episodes: int
    def snapshot(self) -> CounterSnapshot: ...   # immutable copy; what steps, schedules and conditions read
    def register_program(self, program: str) -> None: ...   # at build: since_update counts from the run start
    def new_episode_id(self) -> int: ...          # unique across collectors; restored with the counters

class Condition(Protocol):                # Phase.until, LearnSpec gates, _enabled_when_
    def __call__(self, counters: CounterSnapshot, metrics: Mapping[str, float]) -> bool: ...
# config forms: {env_steps: 1e6} (≥), {updates: 5e4} (all programs: what shared configs use), {updates.main: 5e4}, {since_update.main: 2048}, {wall_s: 3600},
#               {phase.env_steps: N}, {phase.episodes: N} (counted since the current phase started),
#               {metric: eval/win_rate, gte: 0.8}, {all: [...]}, {any: [...]}, {not: ...}

@dataclass
class UpdateBudget:                       # from the schedule to the learner
    updates: int | None
    wall_s: float | None
    programs: list[str] | Literal["all"] = "all"

@dataclass
class UpdateReport:
    updates: dict[str, int]               # per program
    wall_s: float
    stopped_early: bool                   # e.g. KL early stop, budget time limit
    metrics: dict[str, float]

@dataclass
class CollectSpec:                        # Phase.collect
    mode: Literal["train", "eval"]
    selector: DictConfig | None = None    # overrides actor.selector for this phase (e.g. random warm-up, greedy eval)
    target: CollectTarget = ...           # what counts as done per collect call
    sinks: list[str] | Literal["all"] = "all"
    tags: list[str] = ...                 # written into episode meta (e.g. "eval")

@dataclass
class CollectTarget:
    steps: int | None = None
    episodes: int | None = None
    finish_episode: bool = False          # run to the end of the current episode

@dataclass
class CollectReport:
    steps: int
    episodes: list[EpisodeSummary]
    wall_s: float
    overruns: int

@dataclass
class WeightsPacket:
    version: int                          # becomes behavior/policy_version
    state: dict[str, Tensor]              # acting modules only
    steps: dict[str, dict]                # state_dict of every stateful acting-time step, keyed by config path (04 §4.3)
    created_at: float

@dataclass(frozen=True)
class Event:
    kind: str                             # §6
    counters: CounterSnapshot
    payload: Mapping[str, Any]

@dataclass
class RunContext:                         # what hooks receive
    config: DictConfig                    # resolved
    counters: CounterSnapshot
    output_dir: Path
    log: MetricWriter
    checkpoints: CheckpointManager
```

Health and summary records (`SinkHealth`, `SourceHealth`, `ConnHealth`, `EnvHealth`, `EpisodeSummary`, `ResetResult`, `CalibrationData`; `WatchdogAction` and `ParkResult` are in 02 §6) are plain dataclasses defined with the code that produces them; only the fields named in the docs that use them are contractual.
