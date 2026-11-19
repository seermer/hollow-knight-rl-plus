# 02 — Environment

## 1. Structure

`HKEnv` implements `gymnasium.Env` and only sequences its parts. Each part is a protocol chosen by config (`env.<slot>`).

```
HKEnv
 ├─ frame_source  : FrameSource          pixels in
 ├─ input         : InputSink            inputs out (background-safe by default)
 ├─ codec         : ActionCodec          agent action ⇄ InputTimeline
 ├─ clock         : StepClock            pacing, latency accounting
 ├─ signals       : dict[str, SignalSource]   mod / pixel / clock / input / derived (§5.1)
 ├─ obs           : ObsPipeline          native frame → policy observation
 ├─ reward        : RewardFn             default online reward (recomputable)
 ├─ termination   : list[TerminationRule]
 ├─ reset         : ResetProcedure       state machine over menus / loads
 ├─ watchdog      : Watchdog             health checks, invalidation, recovery
 ├─ scenario      : Scenario             calibration and per-fight data used by the parts above
 ├─ feeds         : dict[str, Feed]      raw per-tick inputs other than the frame: mod snapshot, clock, sent input, later audio (§5.1)
 ├─ hooks         : dict[str, EnvHook]   observe reset/step; may add extra/* keys (e.g. native-resolution video, debug overlays)
 └─ mod           : ModConnection | None shared by mod-backed parts; built only if a part needs it (08)
```

Every named collection here (`signals`, `feeds`, `hooks`, `termination`, `obs` transforms, `reward.terms`) follows the same config rules as learning stages: entries keyed by name, `null` removes, ordering by data dependencies and `_after_`/`_before_` (09 §6). Adding a new kind of raw input is a new `Feed`; it does not change `HKEnv`.

A `TensorDictEnvAdapter` wraps any Gymnasium env (HK, Atari, mock) and emits the step record of 01-data-contract §4. Learning code only ever sees the adapter's output, so Atari and HK are interchangeable. The collector depends only on the `EnvAdapter` protocol in `core`:

```python
class EnvAdapter(Protocol):
    record_spec: Composite                 # everything a record may contain (01 §4); known after construction
    action_spec: Composite
    def open(self) -> None: ...            # all I/O starts here (07 §2)
    def reset(self) -> TensorDict: ...     # first record of an episode (is_init = True)
    def step(self, action: TensorDict) -> TensorDict: ...   # next record, aligned per 01 §4.1
    def health(self) -> EnvHealth: ...
    def close(self) -> None: ...
```

Constructors of the env and all its parts do no I/O; `open()` acquires windows, devices, sockets and threads. Before anything is constructed, the env's record spec comes from `describe(cfg)` (07 §2), which is what trick conditions read; the constructed env's `record_spec` must equal it.

## 2. Step sequence

```
tick k:   frame = frame_source.next_after(prev_index, t_min=eligible_from(k), timeout)
                                                    # first eligible frame (§2.1); stale policy if none
          raw   = {name: feed.read(tick, frame) for feeds} | {"frame": frame}
          sig   = run signal sources in dependency order on SignalInputs(raw, prev_sig)
                                                    # includes events/* from event sources
          obs   = obs_pipeline(frame, non-privileged sig)
          rec   = {obs, signals, events, time}         # record t, before the agent acts (01 §4.1)
          r     = reward(prev_rec, rec)                # arrives with obs t; 0 on the first record
          done  = termination(rec, t)
          mask  = codec.mask(sig, codec_state)        # mask/action for record t (§4)
          ── return obs, r, done, info{signals, events, time, mask} to agent ──
          action = agent(...)                       # outside the env
          executed_action = delay_queue.push(action)      # = action when action_delay_ticks = 0 (§2.1)
          timeline, codec_state = codec.decode(executed_action, sig, codec_state, tick_s)
          t_send = frame.t_capture + action_latency     # fixed delay after capture; sent now if already past (lateness logged)
          sub   = input.submit(timeline, at=t_send)
          receipt = input.receipt(sub, timeout=ack_timeout)   # gives t_exec_start for eligible_from(k+1) (§2.1)
          clock.wait_next()                         # next tick starts no earlier than t_exec_start + settle
```

Rules: the env never blocks on the agent's learning; reward and done flags belong to the record they are computed on, per 01 §4.1; `clock` records overruns; the timeline is executed by the sink's own thread so sub-tick releases are honoured.

### 2.1 Timing contract (binding)

| Term | Definition |
|---|---|
| Observation cutoff of record `k` | `frame.t_capture` of the frame used for `obs[k]`. Signals from the mod are aligned to the same game frame counter where available (08 §3) |
| Input executed at tick `k` | The timeline submitted at tick `k`. With no action delay it is `decode(action[k])`; with a delay it is a queued earlier action (see below). Written to `input/*` of record `k` |
| Scheduled send | `t_send[k] = t_capture[k] + action_latency`, recorded as `time/send` |
| Execution start | `t_exec_start[k]`, taken from the sink's receipt (§3.2): the consumption time when the sink acknowledges consumption by the game, otherwise the dispatch time. Recorded as `time/exec_start` with `time/exec_ack ∈ {consumed, dispatched}` |
| Execution interval | `[t_exec_start[k], t_exec_start[k+1])`; held inputs end when the next timeline starts unless the codec carries them on (§4) |
| Eligible next observation | `eligible_from(k+1) = t_exec_start[k] + settle`. `settle ≥ 0` is config, calibrated in M0 from the dispatch → changed-frame latency; for sinks that acknowledge consumption it only needs to cover rendering and capture. `obs[k+1]` must come from a frame with a newer frame index than `obs[k]` **and** `t_capture ≥ eligible_from(k+1)` |

So `obs[k+1]` is always taken after the input executed at tick `k` started. With no action delay that input is `action[k]`, so the transition `(obs[k], action[k]) → obs[k+1]` has the action executing before the next observation. Ticks satisfy `tick_length ≥ action_latency + settle` (checked at build time from config).

- **Receipt timeout or failure.** If no receipt reaches `dispatched` within `ack_timeout`, or the receipt reports `failed`, the env calls `input.release_all()`, notifies the watchdog, and applies `input_failure_policy`: `invalidate` (default: end the episode as truncated with an invalid final record, 01 §4.4) or `assume_sent` (use `t_send` as execution start, set `time/exec_ack = assumed`; for debugging only).

- **Stale or repeated frames.** If no eligible frame arrives within `frame_timeout`, the env applies `stale_policy`: `wait` (keep waiting up to a hard limit, recording the overrun), `repeat`, or `invalidate` (end the episode as truncated with an invalid final record, 01 §4.4). A frame whose index did not advance is never treated as new, except under `repeat`, which is the one explicit exception to the eligibility rule: it reuses the last frame as `obs[k+1]` and sets `time/stale = True` on record `k+1`. It is enforced by the steps that read observations across positions: `StackFrames` (a stale frame inside a stack) and `NStepReturn` (a stale record at `t` or within the horizon) read `time/stale` as an optional input (05 §2). Its training semantics: the record is kept so the episode stays continuous (rewards and signals on it are still real when they come from the mod), but every position whose reach (01 §5) includes a stale observation gets `mask/loss = False`, so no loss learns from an observation that does not follow its action.
- **Intentional action delay.** `action_delay_ticks = d` (default 0) is a separate operating mode, used to reproduce real-time reaction delay under `step_locked`. Observations advance every tick while actions pass through a FIFO queue of length `d`:
  - At tick `k` the agent chooses `action[k]` and it is enqueued; the input executed at tick `k` is the action dequeued, i.e. `action[k − d]`.
  - Record `k` stores what actually executed under `input/executed_action/*` and its origin `input/executed_from_t = k − d`, and the still-queued actions under `input/pending/*`.
  - At reset the queue is filled with the codec's no-op action (`executed_from_t = −1`); at episode end, queued actions are discarded and inputs released, so nothing leaks into the next episode.
  - The eligibility rule applies to the input executed at tick `k`, not to `action[k]`. The transition is still `(obs[k], action[k])`, whose effect first appears in `obs[k+d+1]`; the queue contents are exposed to the policy as the non-privileged observation `obs/pending_actions` so the problem stays Markov. Steps that need the delayed effect declare the extra lookahead through `reach` (01 §5).
- **Clock modes.** In `step_locked` mode `settle` is replaced by the frame counter the mod reports after stepping (08 §4.4); the rule "newer index and after execution" is the same.

### 2.2 Pausing collection vs pausing the game

These are different and must not be confused:

| Operation | Effect | Who |
|---|---|---|
| Pause collection | The collector stops deciding, `input.release_all()` is called, the clock stops ticking | `Collector.pause()` (06 §2) |
| Park the game | The game is brought into a state where idling for an unbounded time has no consequences for the next episode | `ResetProcedure.park()` (§6) |

Learning between episodes requires both. With the mod, parking is a game pause (08 §4.4). Without it, the scenario defines a park state (for example the pause menu, or a room before the fight trigger) that the `PixelResetMachine` drives into and verifies with a detector. A scenario without a verified park state cannot use learn triggers that pause collection mid-run; the build fails for such schedules (06 §5).

## 3. Input (background-safe)

### 3.1 Requirement

The user keeps using the PC while training. Default configurations must not inject into the global input queue, need the game window to have focus, or move the mouse. Findings that shape this:

- `SendInput` injects into the global queue and goes to the focused window, so it takes over the user's keyboard. Excluded from defaults.
- `PostMessage(WM_KEYDOWN…)` to a background window is unreliable in general and Unity reads keyboard through paths that bypass it ([discussion](https://kiwix.lema.org/stackoverflow.com_en_all_2023-11/questions/35408495/sendinput-to-background-window)). Not planned.
- Gamepad input while unfocused depends on the engine's backend: Unity apps with "Run In Background" off receive no input unfocused, and `Windows.Gaming.Input` does not poll unfocused windows, while raw XInput can ([Unity issue](https://issuetracker.unity3d.com/issues/background-input-is-not-working-with-xbox-controller)). Hollow Knight uses Unity with the InControl input library, whose Windows path includes XInput ([InControl](https://github.com/porumbes/InControl)). **Whether HK keeps simulating and reads XInput while unfocused is unverified**; M0 measures it.
- ViGEmBus, the driver behind `vgamepad`, was archived in November 2023 but is still widely installed ([EOL notice](https://docs.nefarius.at/projects/ViGEm/End-of-Life/)). A successor exists ([VIIPER](https://github.com/Alia5/VIIPER), unassessed). The sink isolates this dependency.

### 3.2 Interfaces

```python
class LogicalInput(StrEnum):           # game-level, device-independent
    LEFT, RIGHT, UP, DOWN, JUMP, ATTACK, DASH, CAST, FOCUS, QUICK_CAST, SUPER_DASH, MENU, CONFIRM, BACK

@dataclass(frozen=True)
class InputEvent:
    at: float                          # seconds relative to the tick start
    input: LogicalInput | str          # str allowed for axes, e.g. "move_x"
    value: float                       # 1/0 for buttons, [-1, 1] for axes

@dataclass(frozen=True)
class InputTimeline:
    events: tuple[InputEvent, ...]     # sorted by `at`; may extend beyond the tick (held inputs)
    def encode(self) -> TensorDict: ...    # fixed-size encoding for storage under input/*

@dataclass(frozen=True)
class InputCapabilities:
    background_safe: bool              # does not need focus, does not touch user devices
    axes: bool                         # supports analog axes
    min_event_spacing_s: float
    ack: Literal["dispatch", "consume"]   # how far the sink can confirm execution (§2.1)
    needs: tuple[str, ...]             # e.g. ("vigembus",), ("helper_mod",), ("focus",)

@dataclass(frozen=True)
class InputReceipt:
    id: int
    status: Literal["pending", "dispatched", "consumed", "failed", "superseded"]
    t_dispatched: float | None         # handed to the backend (virtual device report sent, socket write done)
    t_consumed: float | None           # the game read it; only sinks with ack == "consume"
    frame_index: int | None            # game frame on which it was consumed, when known
    error: str | None

class InputSink(Protocol):
    capabilities: InputCapabilities    # includes ack: "dispatch" | "consume"
    def open(self) -> None: ...
    def submit(self, timeline: InputTimeline, at: float) -> int: ...   # non-blocking; returns a submission id
    def receipt(self, id: int, timeout: float = 0.0) -> InputReceipt: ...   # waits up to `timeout`; 0 = poll
    def release_all(self) -> None: ...                                  # idempotent, safe from any thread
    def health(self) -> SinkHealth: ...                                 # connected? last error?
    def close(self) -> None: ...
```

Dispatch and consumption are different events: `XInputPadSink` and `ForegroundKeyboardSink` can only confirm that the report or key event was handed to the OS (`ack = "dispatch"`); `ModSocketSink` can confirm the game frame on which the mod applied the timeline (`ack = "consume"`). `NullSink` acknowledges consumption immediately. The timing contract (§2.1) uses the strongest acknowledgement the sink offers and records which one it was.

`Bindings` (per sink, from config) map `LogicalInput` to device buttons or keys; the game's own binding settings are part of the `Scenario`.

### 3.3 Backends

| Backend | Mechanism | Background-safe | Axes | Status |
|---|---|---|---|---|
| `XInputPadSink` | Virtual Xbox 360 pad through `vgamepad` (ViGEmBus) | Yes, if HK reads XInput unfocused | Yes | Deferred: not measured in M0 (driver not installed; the mod route passed) |
| `ModSocketSink` | Helper mod inside the game receives timelines over a local socket and feeds them to the game's input layer (08 §4.1) | Yes, independent of focus | Yes | **v1 default** (M0 passed) |
| `ForegroundKeyboardSink` | Scancode `SendInput` | **No** | No | Opt-in only: requires `allow_foreground: true`; refuses to submit when the game window is not foreground, so it can never type into another app |
| `NullSink` | Discards | Yes | Yes | Dry runs, replay env, tests |

Build-time rule: if `env.input.capabilities.background_safe` is false and the run config does not set `allow_foreground: true`, the build fails.

The helper mod also keeps the game running in the background, exposes signals, automates resets and controls time (08). Those roles map to different slots (`InputSink`, `SignalSource`, `ResetProcedure`, `StepClock`, plus a `Watchdog` check), so each can be swapped for its vanilla implementation independently.

### 3.4 M0 feasibility matrix

| Check | Pass criterion |
|---|---|
| Game simulates while unfocused / covered | Fight continues and frames change while another app has focus |
| WGC captures the covered window | Frame rate and latency match the uncovered case; minimised state detected and reported |
| `XInputPadSink` reaches the game unfocused | Scripted input sequence produces the expected on-screen movement with another app focused |
| Physical devices isolated | User typing/mouse in another app produces no in-game input; agent input produces none in other apps |
| Latency | Submit → first changed frame distribution, per backend (sets `settle`, §2.1) |
| Park state | The scenario's park state is reached and verified by its detector, and the game stays idle-safe for at least the configured learning time |
| Mod route (if pursued) | Same checks for `ModSocketSink` |

## 4. Action codecs

```python
class ActionCodec(Protocol):
    action_spec: Composite                                   # fields of action/*
    requires_signals: tuple[Key, ...]                        # record keys decode() and mask() receive; checked for privilege (01 §5)
    state_spec: Composite                                    # empty for stateless codecs
    mask_spec: Composite                                     # leaves mask() returns, under mask/ (e.g. action: Binary(N)); empty = no mask
    def initial_state(self) -> TensorDict: ...               # called at every reset
    def decode(self, action: TensorDict, signals: TensorDict, state: TensorDict,
               tick_s: float) -> tuple[InputTimeline, TensorDict]: ...                   # timeline + next state
    def encode(self, observed: InputTimeline, state: TensorDict,
               tick_s: float) -> tuple[TensorDict | None, TensorDict]: ...               # demos → actions; None if not representable
    def mask(self, signals: TensorDict, state: TensorDict) -> TensorDict | None: ...     # legal-action masks per field
    noop: TensorDict                                         # the "no action" value (final records, delay queue)
    required_capabilities: InputCapabilities                 # e.g. axes=True for analog codecs
```

The env passes `decode()` and `mask()` only the keys listed in `requires_signals` (for `decode()`, from the record the action was chosen on), so an undeclared read fails rather than leaking. When `mask_spec` is not empty the env calls `mask()` after every record with the codec state the next `decode()` uses and writes the result into the record (`mask/action`); the mask leaf is privileged if any key the codec reads is. Codecs and masks are part of the acting path: a codec that read privileged signals could steer inputs with internal state, and a mask computed from them would reveal it to the selector. The build refuses a codec whose `requires_signals` are privileged unless `run.allow_privileged_acting`; a mask reaches the selector only through the masked selectors (04 §3), where the acting-path check covers it (01 §5 step 6). Nothing applies a mask by default.

| Codec | `action_spec` fields | Phase |
|---|---|---|
| `MacroDiscrete` | `index: Categorical(N)`; macro table in config | v1 |
| `FactoredButtons` | `buttons: MultiCategorical([3, 3, 2, 2, 2, 2, …])` held for the tick | v1 |
| `Parameterized` | `type: Categorical(N)`, `duration: Bounded(N, low, high)` (parameter per type, only the chosen one used): how long the macro's held inputs stay held; types that hold nothing have `low = high = 0`; longer-than-tick holds carry in `state_spec` (`held`) | M4 |
| `BinnedParameterized` | `type: Categorical(N)`, `duration_bin: Categorical(K)` (indices into a list of durations) | M4 |
| `AnalogStick` | `stick: Bounded(2)`, `buttons: MultiCategorical(…)` | later, needs `axes` |

Codecs are stateful only through this explicit state (e.g. a hold still in progress from the previous tick). The env owns it: it calls `initial_state()` at reset, passes the state into every `decode()` and `mask()`, keeps the returned state, and stores the state used at tick `k` under `input/codec_state/*` of record `k` (spec from `state_spec`). With an action delay (§2.1), `decode()` runs on the action executed at that tick, so the state follows execution order. The demo recorder threads the state through `encode()` the same way. A stateless codec returns its input state unchanged, so replacing it with a stateful one needs no change to the env loop. Codec state that the policy should see is exposed through a non-privileged observation, as with `obs/pending_actions`.

## 5. Frames, observations, signals

Implementations: `ModFrameSource` (`envs/hk/mod_frames.py`, the `env=hk` default: frames shared by the helper mod, 08 §4.4) and `WgcFrameSource` (`envs/hk/capture.py`, window capture). `HKEnv` takes them through a part, `env.frames` (`envs/hk/frames.py`, registry group `frames`): `ModFrames(size, readback, flip_y)` or `WgcFrames(marker)`, chosen with the config group `env/frames=mod|wgc` (`conf/env/frames/`; settings by override, e.g. `env.frames.readback=async`). A part states what to ask the mod for at hello, whether its frames carry their game frame (`exact`), whether frames stop while the window is minimised (`needs_visible`; a reset then restores the window first), and opens the `FrameSource`; a new source is a new part, with no change to `HKEnv`.

```python
@dataclass
class Frame:
    pixels: np.ndarray | torch.Tensor   # native resolution, BGRA/RGB, possibly on GPU
    t_capture: float
    index: int                          # source frame counter, to detect stalls

class FrameSource(Protocol):
    def open(self) -> None: ...
    def latest(self) -> Frame: ...       # newest frame; never blocks longer than a timeout
    def next_after(self, index: int, t_min: float, timeout: float) -> Frame | None: ...   # first frame newer than `index` captured at or after t_min (§2.1)
    def health(self) -> SourceHealth: ...  # fps, last frame age, window state (minimised, lost)
    def close(self) -> None: ...

class ObsPipeline(Protocol):            # list of named ObsTransforms, same named-slot rule as stages
    spec: Composite
    def __call__(self, frame: Frame, signals: TensorDict) -> TensorDict: ...
```

- `ObsPipeline` includes a `MaskRegions` transform driven by the `Scenario`, used to remove HUD regions (or any on-screen overlay) from the policy's view.
- The `ObsPipeline` may read only non-privileged signals (e.g. to place masks); this is checked at build time.
- Stateless by contract: an `ObsPipeline` transform may not keep running statistics. Learned or adaptive normalisation belongs in a `prepare` step, where 04 §4.3 defines how its state reaches the actor.

### 5.1 Signals

**Decision:** the default reward reads the helper mod's signals (boss HP, player HP, events), not pixel estimates. Signals are not tied to one origin: each signal comes from a `SignalSource`, and a run mixes sources freely (some from the mod, some from pixels, some from the clock, some derived from other signals).

```python
class Feed(Protocol):                   # a raw per-tick input channel
    name: str                           # "frame", "mod", "time", "input", later "audio", …
    def open(self, ctx: EnvContext) -> None: ...
    def read(self, tick: TickStats, frame: Frame) -> Any: ...   # aligned to the tick / frame counter
    def close(self) -> None: ...

@dataclass
class SignalInputs:                     # everything a source may read on this tick
    feeds: Mapping[str, Any]            # name → this tick's value; "frame" always present (FrameSource is the frame feed)
    prev: TensorDict | None             # all signals from the previous tick

class SignalSource(Protocol):
    spec: Composite                     # what it writes under signals/<name>/; each leaf's meta carries provenance and privilege (01 §2, 08 §5)
    reads: frozenset[str]               # feed names, plus "prev"
    requires_signals: tuple[Key, ...]   # dependencies on other sources; ordered topologically
    def __call__(self, inputs: SignalInputs, signals: TensorDict, ctx: EnvContext) -> TensorDict: ...
    def calibrate(self, data: Iterable[SignalInputs]) -> CalibrationData: ...   # optional
```

| Provenance | Example sources | Privileged by default |
|---|---|---|
| `mod` | `ModSignal("boss_hp")`, `ModSignal("player_hp")`, `ModEvents` | yes |
| `pixel` | HUD masks, soul gauge, scene state, learned hit detector | no |
| `clock` | episode time, tick index, overrun flag | no |
| `input` | buttons held, actions taken, cast count | no |
| `derived` | deltas, running totals, boss-phase estimate | inherits from what it reads |
| (later) `audio` | loopback audio cues | no |

- `reads` is checked at build time against the configured feeds: a `mod` source in a run without the `mod` feed (and its `ModConnection`) fails to build, with a message naming the source.
- Pixel sources are still used for what must work without the mod: scene detection for the vanilla reset machine, watchdog checks, and evaluation on an unmodified game.
- Events (`events/*`) are produced by sources too (`ModEvents`, or a `derived` source that detects HP drops), not by a separate mechanism.

### 5.2 Reward

The reward stays fully customizable. A `RewardFn` is a named, weighted set of terms, each reading any signals:

```python
class RewardTerm(Protocol):
    requires: tuple[Key, ...]           # signals/*, events/*, time/* keys
    def __call__(self, prev: TensorDict, cur: TensorDict) -> Tensor: ...
    # prev and cur are records with identical batch shape [*B]; returns [*B]. Must be elementwise over
    # batch dims (no reductions across them), so the same term runs online ([1]) and on windows ([B, T-1]).

class RewardFn:                         # configured as reward.terms.<name>: {_target_, weight, _order_}
    terms: dict[str, tuple[RewardTerm, float]]
    def __call__(self, prev: TensorDict, cur: TensorDict) -> TensorDict: ...   # reward + metric/reward/<name>
```

The `RewardTerm` protocol and the `RewardFn` combinator live in `core/reward.py` (09 §1.1), because both the env and the learning step `RewardFromSignals` use them. Game-agnostic terms (signal delta, event bonus, time penalty) live in `components/reward/`; Hollow-Knight-specific ones in `envs/hk/`.

- Example terms (config, not spec): damage dealt from `signals/boss_hp` deltas, damage taken from `signals/player_hp`, terminal win/death from `events/*`, a time term from `signals/clock/*`.
- Per-term values are written under `metric/reward/<name>` online, so each term's contribution is logged.
- Reward functions may read privileged signals. Their output then inherits the privilege (01 §2), so the acting path cannot read the reward either.
- The same `RewardFn` runs online and in the `RewardFromSignals` prepare step, so changing it relabels stored data consistently (signals are stored raw, 01 §4). On a `[B, T]` window the step computes `reward[:, 1:] = RewardFn(window[:, :-1], window[:, 1:])` and keeps `reward[:, 0]` as stored, after zeroing positions where `is_init` is true. Index 0 has no predecessor in the window, and under 01 §4.1 no transition starting inside the window reads it; a step that does need it declares `context` one larger (01 §5).

## 6. Reset, termination, watchdog

```python
class ResetProcedure(Protocol):
    def run(self, env: EnvHandles) -> ResetResult: ...   # blocking; returns first observation or failure
    def park(self, env: EnvHandles) -> ParkResult: ...    # drive into the scenario's idle-safe state and verify it (§2.2)
    can_park: bool                                         # false if the scenario defines no verified park state
# PixelResetMachine additionally takes `states: Mapping[str, ResetState]` as data
# (each: detector(frame, signals) → bool, actions: InputTimeline, timeout_s, next); ModReset needs none.

class TerminationRule(Protocol):
    requires: tuple[Key, ...]                                            # signals/*, events/*, time/* keys
    def __call__(self, cur: TensorDict, t: int) -> Termination | None: ...   # terminated / truncated + reason

class Watchdog(Protocol):
    def check(self, health: EnvHealth) -> WatchdogAction: ...

@dataclass(frozen=True)
class WatchdogAction:
    kind: Literal["ok", "invalidate", "recover", "abort_run"]
    invalid_from_t: int | None = None    # start of the invalid interval (01 §4.4); None = start of the episode
    reason: str = ""

@dataclass(frozen=True)
class ParkResult:
    ok: bool
    state: str                           # the park state reached (e.g. "mod_paused", "pause_menu")
    verified_by: str                     # detector or mod reply that confirmed it
    reason: str = ""

@dataclass(frozen=True)
class Termination:
    kind: Literal["terminated", "truncated"]
    reason: str                          # "win", "death", "timeout", "invalid_screen", …; logged under info and episode meta

@dataclass
class EnvHandles:                        # what a ResetProcedure may drive
    frame_source: FrameSource
    input: InputSink
    clock: StepClock
    signals: Callable[[], TensorDict]    # runs the signal sources on the current frame
    mod: ModConnection | None
```

On any exit path (exception, kill switch, watchdog abort) the env calls `input.release_all()`. A global kill switch is a `pynput` listener on a configurable hotkey; it only listens and does not inject.

Implementations: `ModReset` asks the helper mod to load the scenario directly (08 §4.3). `PixelResetMachine` navigates menus through the same `InputSink` as play, using frame detectors, and is what runs on an unmodified game. Both are background-safe whenever the input sink is.

## 7. Clock

```python
@dataclass(frozen=True)
class TickStats:
    k: int                                # tick index
    t_start: float
    t_end: float
    overrun_s: float                      # 0 if on time
    frame_index: int | None               # game frame counter, when the clock knows it (ModClock)

@dataclass
class EnvContext:                         # passed to feeds, signal sources and other env parts at open()
    scenario: Scenario
    clock: StepClock
    mod: ModConnection | None
    log: MetricWriter
    rng: np.random.Generator
    allow_foreground: bool

class StepClock(Protocol):
    def start(self) -> None: ...
    def tick_start(self, k: int) -> float: ...
    def wait_next(self) -> TickStats: ...          # sleeps to the next tick; returns overrun info
    def pause(self) -> None: ...; def resume(self) -> None: ...   # around resets and learning between episodes
```

The rate, `action_latency` (fixed delay between capture and send, to keep latency constant), `settle`, `frame_timeout`, `stale_policy`, `action_delay_ticks` and overrun policy (skip, stretch, invalidate) are config values; their meaning is fixed by §2.1. A variable-rate or event-driven clock implements the same protocol.

Implementations: `RealtimeClock` (wall time, game at 1×) and `ModClock` with modes `step_locked` (game paused between decisions, advanced N frames per step) and `accelerated` (time scale > 1); see 08 §4.4 for capture sync and transfer caveats. The clock reports its mode in `time/*` and episode metadata, so data from different modes can be told apart.

## 8. Scenario

A `Scenario` is data, not code: window title, resolution, HUD regions, templates for scene detection, boss metadata (max HP, phases) where known, the reset state machine definition, mask regions, and the game's input bindings. One YAML per scenario in `conf/scenario/` (09 §1); plugins can add scenarios through their own config directory. Calibration artefacts live next to it and are versioned.

## 9. Envs without the game

| Env | Purpose |
|---|---|
| `MockEnv` | Deterministic, fast; exercises every contract including recurrent and hybrid fields |
| Atari (ALE via Gymnasium) | Validates presets against published results |
| `ReplayEnv` | Plays recorded episode files as a `FrameSource` (with `NullSink`) to test pixel signal sources, reset detection and the obs pipeline |
| `RealtimeWrapper` | Steps any sim on a wall-clock thread, to test async drivers and clock behaviour without the game |
