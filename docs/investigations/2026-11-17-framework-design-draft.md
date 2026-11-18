# hollow-knight-rl-plus — framework investigation and draft design

Status: draft for review · 2026-11-17 · no code written yet
Followed by: [framework specification](../spec/00-overview.md), which records the decisions taken since and takes precedence where the two differ (§13 questions 3–8 are answered or reframed there)

## 1. Summary

**Recommendation:** build our own thin framework whose core is a *composable update pipeline over a shared batch contract*, and borrow components (not loops) from existing libraries.

- **Data contract:** `TensorDict` batches with documented keys. Every component reads and writes named keys, so a trick written once works in any method that provides the keys it needs.
- **Borrowed components:** `torchrl.data` (storages, samplers, writers, memmap, PER), `torchrl.objectives.value.functional` (GAE, TD(λ), V-trace), selected `torchrl.modules`, Gymnasium's env API, Hydra for config composition.
- **Not borrowed:** anyone's trainer, collector or monolithic algorithm class. Those are where libraries trade flexibility for convenience, and where the real-time constraints of this project break their assumptions.
- **An algorithm is a preset**, not a class hierarchy: a named arrangement of small steps (batch transforms → target computers → loss terms → optimizer rule → hooks). Rainbow, PPO and CQL differ in which steps are plugged in, which buffer/sampler they use, and which schedule runs them.
- **On-policy / off-policy / online / offline are not base classes.** They fall out of three independent choices: buffer (writer + sampler), update loop, and schedule.

Three findings shaped the design more than anything else:

1. **Vanilla Hollow Knight shows no boss HP.** The policy's observations stay pixel-only either way. Whether the *reward* may use a signal-reading mod (such as an HP bar) is **undecided**: a mod is acceptable in principle, and a vanilla-only route exists but carries more risk. Both are designed for (§5.3, §13).
2. **The game runs in real time, in one instance, at 1× speed.** Roughly 36k agent steps per hour of fight time at 10 Hz. Sample efficiency and data reuse matter far more than throughput, and the training loop must not assume the environment waits (§9).
3. **Hollow Knight movement is not analog.** The Knight runs at one speed. The continuous quantities in the game are *durations* (jump hold, focus hold, nail-art charge, how long to keep moving), so "hybrid" here means a parameterized action space of discrete button plus continuous hold time (§5.4).

## 2. Requirements

| # | Requirement | Design consequence |
|---|---|---|
| R1 | Policy observes pixels only; no memory access, mods, or internal data | Capture + HUD parsing layer. Source of reward signals is a separate, open choice (§5.3) |
| R2 | Outputs valid in-game actions; discrete or discrete+continuous | Pluggable `ActionCodec` between agent action space and button timeline |
| R3 | Baselines: Rainbow DQN and PPO | First two presets; both must be expressible without special-casing |
| R4 | Online, offline, on-policy, off-policy | Family = buffer × update loop × schedule, each swappable |
| R5 | **Customize almost every step; a small trick should be easy to add to several methods** | Step pipeline with named slots, key contracts, config patches |
| R6 | Reuse libraries where it does not cost flexibility | Component-level adoption behind our own thin interfaces |

Implicit constraints found during investigation:

- Windows 11, Python 3.12, single RTX 5080 (16 GB) shared by the game, inference and training.
- One environment instance, real time, with a slow reset (menu + load screens).
- Environment data is the scarce resource. Everything collected should be kept and reusable.

## 3. Investigation findings

### 3.1 Prior work on Hollow Knight and similar games

| Work | Setup | Takeaway |
|---|---|---|
| ailec0623/DQN_HollowKnight (Cui, 2021) | DQN; per [OC-STORM's related work](https://arxiv.org/abs/2501.16443), relied on a black-background mod | Not compatible with R1 |
| [OC-STORM](https://arxiv.org/abs/2501.16443) (2025) | Object-centric world model on top of STORM, few annotated frames | Reports best sample efficiency on HK bosses; world models are a realistic later target |
| [Xia, course project](https://qianjun-xia.github.io/projects/hollowknight) | STORM on HK and Silksong, pixels plus HP variables | Same direction; no code found |
| [DSLE](https://arxiv.org/abs/2608.09902) (Dark Souls, 2026) | Gymnasium env, pixels, sparse terminal reward | PPO and DQN showed no learning after tens of wall-clock hours (≤0.33% wins on the tutorial boss). Sparse reward plus naive deep RL does not work in this setting; report survival time and damage, not only win rate |

### 3.2 RL libraries

Versions are the latest on PyPI as of 2026-11-17. "Resolved" means `uv` resolved torch 2.15.0, torchrl 0.15.0, tensordict 0.15.6, gymnasium 1.4.0, hydra-core 1.3.8, dxcam 0.3.0, windows-capture 2.0.1 and vgamepad 0.2.0 together for Windows / Python 3.12. Nothing was installed or run.

| Library | Version | Verdict | Reasoning |
|---|---|---|---|
| **tensordict** | 0.15.6 (2026-11) | **Adopt** as batch type | Dict of tensors with batch dims: indexing, stacking, nesting, device moves, memmap. Standalone package |
| **torchrl** | 0.15.0 (2026-11) | **Adopt components** | Most modular library available. Replay buffers split into storage / sampler / writer / transform; functional return estimators; noisy and distributional modules; offline dataset loaders. Actively released |
| torchrl collectors, trainers | — | Do not adopt | Assume a synchronous, pausable env and own the loop |
| torchrl loss modules | — | Reference, optional wrapping | Cover DQN, C51, PPO, SAC, CQL, IQL, TD3+BC, Dreamer, TD-MPC2. Each bundles target computation and loss in one class, so inserting a trick mid-way means subclassing. No QR-DQN or IQN |
| **gymnasium** | 1.4.0 | **Adopt** env API | Standard interface, spaces, wrappers; lets us test on Atari with the same code |
| **hydra-core** | 1.3.8 | **Adopt** (see §10) | Config groups and `_target_` instantiation make component swapping a config change |
| tianshou | 2.0.1 (2026-04) | Reference only | v2 cleanly separates `Algorithm` from `Policy` and types on-/off-policy/offline, but tricks still live inside inherited algorithm classes, and collector/trainer are coupled |
| stable-baselines3 | 2.9.2 | Not used | Monolithic by design. Useful only as a sanity baseline on Atari |
| cleanrl | 1.2.0 (2023, py<3.11) | Reference only | Best source for implementation details of PPO, C51, Rainbow. Single-file style is the opposite of R5: every trick is copy-pasted per file |
| d3rlpy | 2.8.1 (2025-03) | Reference only | Good offline algorithm coverage; monolithic |
| pearl-rl | 0.1.2 (2025-06) | Design inspiration | Agent as policy learner + exploration module + replay buffer + history summarizer is close to what we want; release is stale |
| skrl, agilerl, pufferlib, sample-factory | — | Not used | Optimized for vectorized simulators and throughput |
| pfrl | 0.4.0 (2023) | Not used | Unmaintained |
| minari | 0.5.4 | Optional export | Standard offline format; pixel data volumes favor our own episode files |

Adoption rule: a third-party piece is used only if it (a) works standalone, (b) sits behind an interface we define, so it can be replaced, and (c) does not own the loop.

### 3.3 Algorithms worth supporting

The design does not depend on this list. It is here to make sure the abstractions can express each family.

| Family | Methods | What they need from the framework |
|---|---|---|
| Value-based, off-policy | DQN, Rainbow, QR-DQN/IQN, PQN | Replay, PER, n-step, target nets, distributional heads, noisy layers |
| Data-efficient value-based | DrQ(ε), SPR, SR-SPR, [BBF](https://arxiv.org/abs/2305.19452) | Augmentation, auxiliary losses, high replay ratio, periodic resets, schedules on n and γ |
| On-policy | PPO (+ recurrent) | Rollout storage, GAE, epochs/minibatches, behavior log-probs |
| Offline | BC, CQL, IQL, discrete variants | Immutable datasets, regularizer loss terms |
| Offline → online | RLPD, Cal-QL, DQfD | Mixed sampling from dataset + fresh replay, phase schedule |
| Hybrid action | P-DQN, MP-DQN, H-PPO, HyAR | Composite action heads and selectors |
| Model-based | DreamerV3, STORM, DIAMOND, [EfficientZero V2](https://arxiv.org/abs/2403.00564), TD-MPC2 | Sequence sampling, model losses, imagined rollouts as a data source |
| General model-free | [MR.Q](https://arxiv.org/abs/2501.16142) | Same pieces as above |

At 10 Hz, the Atari-100k budget equals about 2.8 hours of fight time. That is the regime the data-efficient methods were built for, which makes BBF-style tricks the likely path beyond the Rainbow baseline.

### 3.4 Real-time interaction

- Standard RL code assumes the environment pauses while the agent thinks and learns. Here it does not. [Riemer et al. (ICLR 2025)](https://arxiv.org/abs/2412.14355) show that sequential interact-then-learn loops degrade with model size in real time, and asynchronous inference and learning fix it.
- Action delay must be constant to keep the MDP consistent. A step clock with fixed latency is better than "as fast as possible" ([delays survey](https://arxiv.org/abs/2309.11096)).
- Hollow Knight gives two things most real-time settings lack: the reset sits in menus for seconds, and the agent can wait at the Hall of Gods statue indefinitely. Learning between episodes is free of real-time pressure.

### 3.5 Capture and input on Windows

| Option | Version | Mechanism | Notes |
|---|---|---|---|
| `windows-capture` | 2.0.1 (2026-08) | Windows Graphics Capture, Rust backend | Targets a window by name; event-driven frames; also ships a DXGI duplication session. WGC captures occluded (not minimized) windows |
| `dxcam` | 0.3.0 (2026-03) | Desktop Duplication | Monitor region capture; window must be visible. Previously unmaintained, released again in 2026 |
| `mss` | 10.2.0 | GDI BitBlt | Slowest, simplest; fallback |
| Own `SendInput` wrapper (ctypes) | — | Scancode keyboard events | ~50 lines, exact timing control. `pydirectinput` (last release 2021) adds nothing we need |
| `vgamepad` | 0.2.0 (2026-10) | Virtual Xbox/DS4 pad via ViGEmBus driver | Does not hijack the keyboard. Driver install required; upstream driver is no longer developed (verify it still installs cleanly) |
| `pynput` | 1.8.2 | Global keyboard listener | For recording human demonstrations and a kill-switch hotkey |

All of these need a short feasibility spike on the actual machine before committing (§12, M0).

## 4. Design principles

1. **Small parts, narrow interfaces, composition.** No deep inheritance. A component is a callable with declared inputs and outputs.
2. **One data contract.** Components talk through named keys in a `TensorDict`, never through each other's attributes.
3. **Math is pure, glue is keyed.** Returns, projections and loss formulas are plain-tensor functions in `ops/`. Only the component layer knows key names. This keeps the math testable and limits TensorDict lock-in to glue code.
4. **Everything is a named slot.** Every step in every stage has a name, so config can replace, remove or insert around it.
5. **Fail at build time.** Each component declares the keys it `requires` and `provides`. The pipeline is validated before any game time is spent.
6. **Escape hatch at every layer.** An algorithm may override the whole `update()` and still reuse buffers, collectors, schedules and logging. Flexibility must never require fighting the framework.
7. **Raw data is kept; derived data is recomputed.** Store frames, HUD signals, button events and timestamps. Rewards, frame stacks, n-step returns and advantages are computed at sample time, so changing them does not invalidate collected data.
8. **Game-agnostic core.** Hollow Knight is one environment plugin. The same algorithms must run on Atari for validation against published numbers.

## 5. Environment layer

### 5.1 Structure

```
HKEnv (gymnasium.Env)
 ├─ FrameSource        capture backend (WGC / DDA / mss / recorded-episode replay)
 ├─ InputSink          keyboard SendInput / virtual gamepad / null (dry run)
 ├─ SignalExtractor[]  native-res frame → {player_hp, soul, boss_hp?, hit?, scene}
 ├─ ResetProcedure     state machine over menus and load screens
 ├─ ActionCodec        agent action ⇄ button timeline
 ├─ StepClock          fixed-rate pacing and latency accounting
 └─ Scenario           boss, difficulty, HUD calibration, timeouts
```

Each part is an interface with a registry entry, chosen in config. `HKEnv` itself only sequences them.

`step()` returns the processed observation, a default reward, `terminated`/`truncated`, and an `info` holding raw signals, timestamps and the executed button timeline. Generic Gymnasium wrappers (resize, grayscale, last-action channel) sit on top.

### 5.2 Timing

- `StepClock` paces steps at a configured rate and blocks until the next tick. It records capture time, action-send time, and overruns per step. These go into the buffer and the logs.
- A dedicated input thread executes sub-tick button releases (a short jump shorter than one tick). Python ≥3.11 `time.sleep` uses high-resolution timers on Windows, which is sufficient.
- The decision rate is a config value. It is an MDP design choice, not a performance limit: capture and a small CNN on the GPU both fit well inside a 60 Hz frame.

| Rate | Pros | Cons |
|---|---|---|
| ~5–8 Hz | Short horizons, cheap | Coarse control; durations must be explicit actions |
| 10–15 Hz | Human-like reaction time | Middle ground |
| 20–30 Hz | Holds emerge from repeating an action; no timed macros | Longer credit assignment; 2–5× more steps per fight |

### 5.3 Signals and reward

Signals are extracted from the native-resolution frame before downscaling. Each extractor is a plugin with its own calibration data.

| Signal | Source in vanilla | Reliability |
|---|---|---|
| Player masks | HUD, top-left | Expected high; fixed HUD layout per resolution, needs calibration |
| Soul gauge | HUD orb fill level | Expected high; needs calibration |
| Scene state (menu, loading, fight, death, victory) | Template matching / frame statistics | Medium; drives resets and termination |
| **Boss HP** | **Not displayed** | — |

How to obtain the damage-dealt signal is **undecided**. A mod that only exposes signals such as HP is acceptable in principle; the policy's observations remain pixel-only in both routes. The two routes:

| | Route A: signal-reading mod | Route B: vanilla only |
|---|---|---|
| Source | Boss HP exposed directly by a mod (or, less robustly, an on-screen HP bar read from pixels) | Layers 1–4 below |
| Reliability | High; exact HP | Depends on the soul proxy and a learned detector |
| Effort | Low; reading values inside the game is a standard mod technique | Higher; needs the M0 measurement and labeled data |
| Constraints | Mod must be installed for training. If it draws on screen, that region must be masked out of the policy's observation so the trained policy also works on the unmodified game | None on the game |
| Evaluation | Can run on the unmodified game | Same setup as training |

The routes combine: Route A can also serve only as ground truth to validate or label Route B's detector, with training rewards still coming from Route B.

Route B builds the signal in layers, each usable on its own:

| Layer | Signal | Covers | Gap |
|---|---|---|---|
| 1 | **Soul gain as a nail-hit proxy.** Each nail hit grants soul and the gauge is visible | Nail hits while soul is not full | Blind when soul is full; blind to spell hits; soul also drops on cast and focus, so only increases count |
| 2 | **Learned hit detector.** Small classifier on the enemy hit-flash and impact effects | Nail hits at full soul; spell hits | Needs labels and per-boss validation |
| 3 | **Estimated boss HP** = known max HP − Σ detected hits × known damage | A dense progress signal and a fight-phase feature | Drifts with detector errors; corrected only at the win event |
| 4 | **Terminal events**: win, death, fight duration | Ground truth for evaluation and a terminal reward | Too sparse alone, per DSLE |

Labels for layer 2 can come from layer 1: every soul increase marks a frame window containing a real nail hit, which gives positive examples with no manual work. Spell hits need a small hand-labeled set from recorded episodes.

A known side effect of using layer 1 alone: the agent is rewarded for spending soul so that hits stay visible. That happens to be reasonable play, but it is a shaping artifact and should be checked against win rate.

Audio cues through loopback capture are a further vanilla-compatible source (no mod, no memory access), kept as a fallback because they are not pixels.

The choice does not affect the framework: a mod-backed HP reader, the soul proxy and a learned detector are all interchangeable `SignalExtractor`s feeding a `RewardFn(prev_signals, signals, events)`. Raw signals are stored, so the reward function can be changed and data relabeled later (principle 7). Because a learned detector will improve over time, stored episodes can also be re-scored with a newer detector.

Episode end: win and death are `terminated`; timeout, lost focus, or an unrecognized screen are `truncated`, and the episode is flagged invalid so the buffer can drop it.

### 5.4 Action space

The physical layer is always the same: a **button timeline**, the set of logical buttons (left, right, up, down, jump, attack, dash, focus/cast, quick-cast) with press and release offsets inside the tick. `InputSink` executes it.

`ActionCodec` maps an agent action space to that timeline and back:

- `decode(agent_action) → ButtonTimeline` for acting.
- `encode(ButtonTimeline) → agent_action` for turning recorded human play into training data.
- `space` — the Gymnasium space the policy must produce; optional `mask(signals)` for illegal actions (casting with no soul).

| Codec | Agent space | Policy heads it fits |
|---|---|---|
| `MacroDiscrete` | `Discrete(N)`, a hand-picked list of button combinations, optionally including timed holds | Any DQN, categorical PPO |
| `FactoredButtons` | `MultiDiscrete`: horizontal{−,L,R} × vertical{−,U,D} × jump × attack × dash × cast, held for the tick | Flattened joint for DQN, branching Q (BDQ), multi-categorical or autoregressive PPO |
| `Parameterized` | `Dict(type: Discrete, params: Box)` — button choice plus hold duration | P-DQN / MP-DQN, hybrid PPO, HyAR |
| `BinnedParameterized` | Same, with durations discretized | Any discrete method |

Because movement speed is not analog, "continuous movement" is modeled as continuous *duration*. At 20–30 Hz with `FactoredButtons`, durations emerge from repeating the action and no continuous head is needed. At lower rates, `Parameterized` makes them explicit. Both are supported; which one works better is an experiment.

### 5.5 Reset and robustness

- `ResetProcedure` is a state machine per scenario (Hall of Gods statue: detect challenge prompt → select difficulty → wait for load → detect fight start). States and transitions are data, not buried in `reset()`.
- Watchdog: on lost focus, crash, or an unknown screen, release every button, try to recover, and mark the episode invalid.
- All buttons are released on any exit path. A global hotkey stops the agent, since it controls the keyboard.

### 5.6 Environments without the game

| Env | Purpose |
|---|---|
| Atari via ALE (Gymnasium) | Validate each preset against published curves before spending game hours |
| `RealtimeWrapper` (any sim stepped by a wall-clock thread) | Exercise the asynchronous machinery, as in Riemer et al. |
| `ReplayEnv` (recorded episodes as a frame source) | Unit-test signal extractors and reset detection on real footage |
| `MockEnv` | Fast tests of the pipeline and schedules |

## 6. Data layer

### 6.1 Step record

Stored once per environment step, trajectory-ordered:

| Key | Content |
|---|---|
| `obs` | Single processed frame, `uint8` (not stacked) |
| `action` | Agent-space action |
| `buttons` | Executed button timeline (compact encoding) |
| `signals/*` | Raw extracted signals (hp, soul, events) |
| `reward` | Default reward as computed online (cache; recomputable) |
| `terminated`, `truncated`, `valid` | Episode flags |
| `episode_id`, `t` | Trajectory identity and index |
| `time/*` | Capture and action timestamps, overrun flag |
| `behavior/*` | `log_prob`, `value`, `epsilon`, `policy_version` — whatever the actor emitted |

The terminal observation is stored. `next_obs` is not duplicated; it is recovered by indexing.

### 6.2 Buffers

A buffer is `Storage` + `Writer` + `Sampler` + sample-time transforms, behind our own `Buffer` interface with a torchrl-backed implementation. Samplers return windows of shape `[B, T]`; a plain transition batch is the case where `T` covers frame stack plus n-step. One storage layout therefore serves frame stacking, n-step returns, GAE, recurrent policies and world models.

| Family | Writer | Sampler | Cleared |
|---|---|---|---|
| Off-policy | Ring (FIFO) | Uniform / prioritized / slice | Never |
| On-policy | Append | Without replacement, epochs | After each update |
| Offline | Immutable | Any | Never |
| Offline → online | Dataset + ring ensemble | Mixed ratio (e.g. 50/50) | Never |

Relevant torchrl parts: `LazyTensorStorage`, `LazyMemmapStorage`, `PrioritizedSampler`, `SliceSampler`, `PrioritizedSliceSampler`, `SamplerWithoutReplacement`, `ImmutableDatasetWriter`, storage/sampler ensembles, storage checkpointers.

Sizing: 1M frames is about 7 GB at 84×84 gray, 26 GB at 160×160 gray, 110 GB at 192×192 RGB. A full day at 10 Hz is under 0.9M steps, so memmap storage on disk is comfortable.

### 6.3 Datasets

- Every run writes **episode files** (frames at an archive resolution, signals, buttons, timestamps, metadata: scenario, codec, policy version). This is unconditional; it is how offline datasets come to exist.
- A **demonstration recorder** captures human play through the same `FrameSource` plus a keyboard listener, and `ActionCodec.encode` converts it into agent actions.
- A dataset is a set of episode files plus a manifest. Loading re-derives observations at the configured resolution, which is why the archive resolution should be higher than any training resolution.
- Optional export to Minari for use with other tools.

## 7. Agent layer

- **Model** = named modules: `encoder` (pixels → latent), optional `core` (recurrent / transformer), `heads` (Q, dueling, categorical C51, quantile, policy, value, hybrid, auxiliary projections). Each is a plain `nn.Module` wrapped with in/out keys (`tensordict.nn.TensorDictModule`), so the network code itself has no framework dependency.
- Layer-level tricks are constructor arguments, not subclasses: `linear_cls=NoisyLinear`, normalization, activation, init, width scale.
- **ActionSelector** turns head outputs into an agent action and behavior extras: greedy, ε-greedy with a schedule, Boltzmann, sampling from a policy distribution, noisy-net resampling, composite selectors for hybrid actions, action masking.
- **Actor** = inference copy of the model + selector. **WeightSync** decides when the learner's weights reach the actor (every k updates, per episode, or continuous in async mode).

## 8. Learning layer

This is the part R5 is about.

### 8.1 The step primitive

```python
class Step(Protocol):
    requires: tuple[Key, ...]   # keys read from the batch
    provides: tuple[Key, ...]   # keys written to the batch
    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict: ...
```

`LearnerContext` carries the online modules, target modules, optimizers, counters (env steps, updates, episodes), the buffer handle, RNG and logger.

### 8.2 Stages of one update

| Stage | Role | Examples |
|---|---|---|
| `update_loop` | How batches are drawn for one learner call | `Replay(n_updates)`; `Epochs(E, minibatches, pre=[ComputeValues, GAE])` |
| `sampler` | Which data | Uniform, prioritized, slice, mixed |
| `prepare` | Batch transforms, no grad | Frame stacking, reward from signals, n-step fold, augmentation, advantage normalization |
| `targets` | Bootstrap targets, no grad | Double-Q, C51 projection, quantile, Munchausen, λ-returns |
| `losses` | Loss terms; each writes `loss/<name>` and diagnostics | TD (Huber / categorical / quantile), clipped surrogate, value, entropy, BC, CQL penalty, SPR |
| `optimize` | Losses → optimizers | Weights, parameter groups, grad clipping, AMP, accumulation |
| `after` | Hooks after the step | PER priority update, hard/Polyak target update, noise reset, periodic network reset, KL early stop |

Every stage is a dict of *named* steps with an order, so a config can set one entry, null it out, or add a new one without restating the rest.

### 8.3 Presets

```yaml
# algo/rainbow.yaml (illustrative)
update_loop: {_target_: Replay}
sampler:     {_target_: Prioritized, alpha: 0.5}
prepare:
  frames:    {_target_: StackFrames, k: 4}
  reward:    {_target_: RewardFromSignals}
  nstep:     {_target_: NStepReturn, n: 3}
  augment:   null
targets:
  q:         {_target_: CategoricalTarget, double: true, atoms: 51}
losses:
  td:        {_target_: CategoricalTDLoss, use_is_weights: true}
optimize:    {_target_: SingleOptimizer, clip_norm: 10}
after:
  priority:  {_target_: UpdatePriorities, source: td_error}
  target:    {_target_: HardTargetUpdate, every: 8000}
  noise:     {_target_: ResetNoise}
```

```yaml
# algo/ppo.yaml (illustrative)
update_loop: {_target_: Epochs, epochs: 4, minibatches: 4,
              pre: {values: {_target_: ComputeValues}, adv: {_target_: GAE, lmbda: 0.95}}}
sampler:     {_target_: WithoutReplacement}
prepare:
  frames:    {_target_: StackFrames, k: 4}
  adv_norm:  {_target_: NormalizeAdvantage}
  augment:   null
losses:
  policy:    {_target_: ClippedSurrogate, clip: 0.1}
  value:     {_target_: ValueLoss, coef: 0.5, clip: true}
  entropy:   {_target_: EntropyBonus, coef: 0.01}
optimize:    {_target_: SingleOptimizer, clip_norm: 0.5}
after:
  kl_stop:   {_target_: KLEarlyStop, target: 0.02}
```

Other methods as differences from these:

| Method | Expressed as |
|---|---|
| DQN | Rainbow with uniform sampler, `DoubleQTarget` off, Huber `TDLoss`, no noisy layers |
| QR-DQN / IQN | Swap `targets.q` and `losses.td`, swap the head |
| Discrete CQL | DQN + `losses.cql: CQLPenalty` + offline schedule |
| BC | `losses: {bc: BehaviorCloning}` + offline schedule |
| DQfD-style | Rainbow + `losses.margin` + mixed sampler over demos and replay |
| BBF-style | Rainbow + `augment` + `losses.spr` + `after.reset` + schedules on n and γ + high replay ratio |

### 8.4 Adding a trick to several methods

A trick is one component plus a config patch that names its slot.

| Trick | Slot | Works with |
|---|---|---|
| DrQ random-shift augmentation | `prepare.augment` | Anything that reads `obs`: DQN, Rainbow, PPO, CQL, BC |
| Different reward shaping | `prepare.reward` | Everything, including already-collected data |
| SPR auxiliary loss | `losses.spr` + a projection head; declares a minimum window length | Any method with a shared encoder |
| Periodic network resets | `after.reset` | Any method |
| Polyak instead of hard target | `after.target` | Any method with target nets |
| New exploration scheme | `actor.selector` | Any method whose head it can read |
| Munchausen bonus | `targets.q` wrapper | Value-based methods |

```
python -m hollow_knight_rl_plus.train algo=rainbow +trick=[drq,resets]
python -m hollow_knight_rl_plus.train algo=ppo     +trick=drq
```

At build time the pipeline checks the key graph. Enabling `UpdatePriorities` with PPO fails immediately with "requires `td_error`, which no step provides", not an hour into a run.

### 8.5 Alternatives considered

| Approach | Why not |
|---|---|
| Single-file algorithms (CleanRL style) | Most hackable per file, but a trick must be re-implemented in each file. Directly contrary to R5 |
| Inheritance tree (SB3, Tianshou) | Tricks land in base-class methods; combining two tricks needs multiple inheritance or forks |
| Fully generic key-wired graph (everything a `TensorDictSequential`) | Maximum flexibility, but algorithms become unreadable config. Fixed named stages keep a recognizable shape |
| TorchRL loss modules as the unit | Too coarse; the interesting insertion points are inside them |

The escape hatch remains: an `Algorithm` subclass with a hand-written `update()` is a first-class citizen, for methods that do not fit the stages (planning, imagination rollouts).

## 9. Orchestration

```
          ┌────────── Runner (executes Schedule phases, emits events) ──────────┐
          │                                                                      │
   Collector ── step records ──► sinks: Buffer writer · Episode files · Metrics  │
   (env + actor)                                │                                │
          ▲                                     ▼                                │
          └──── WeightSync ◄──── Learner (update_loop → pipeline, §8) ◄──────────┘
```

- **Collector** owns the env and actor. `collect(until=…)` pushes step records to sinks.
- **Learner** owns modules, optimizers and the pipeline. `update()` runs one `update_loop`.
- **Runner** runs a **Schedule**: a list of phases, each with a collect spec, an update spec and an end condition.
- **Events** (`run_start`, `episode_start/end`, `step`, `collect_end`, `update_start/end`, `eval`, `checkpoint`) drive logging, evaluation, checkpointing and any user hook.

| Schedule | Behavior | Real-time cost |
|---|---|---|
| `EpisodeBoundary` (proposed default) | Collect a full episode with frozen weights; run updates while the game sits in menus; start the next fight when done | None. Arbitrary replay ratio; wall-clock grows with update count |
| `SyncRatio` | k env steps, then m updates, inside the step budget | Updates must fit in one tick; caps replay ratio |
| `Async` | Learner in its own thread or process; actor never waits | GPU contention and jitter; needed only if waiting at the statue becomes the bottleneck |
| `Offline` | Updates only, from a dataset | — |
| `Phased` | Sequence, e.g. random warm-up → offline pretrain → online fine-tune | — |

PPO under `EpisodeBoundary` uses rollouts that end on episode boundaries (collect at least T steps, then finish the episode) so that no update lands mid-fight.

Evaluation is another phase type: greedy actor, N episodes, reporting win rate, damage taken, hits landed, fight duration, and video.

## 10. Configuration and registry

- **Hydra** with one config group per swappable layer: `env/`, `scenario/`, `capture/`, `input/`, `action_codec/`, `signals/`, `reward/`, `model/encoder/`, `model/head/`, `buffer/`, `algo/`, `trick/`, `schedule/`, `logger/`.
- Components are instantiated from `_target_` paths, so user code outside the package can be plugged in without registration. A registry of short names exists for convenience only.
- Stages are dicts keyed by step name with an `order` field, not lists. Hydra can override or null a dict entry from the command line; it cannot patch a list.
- `trick/*.yaml` files are global patches that set specific slots, combinable as `+trick=[a,b]`.
- The fully resolved config, git commit and dependency versions are saved with every run and every dataset.

Alternative: typed Python configs (dataclasses + `tyro`). Better IDE support and type checks, weaker composition from the command line. The component interfaces do not depend on this choice.

## 11. Cross-cutting concerns

| Concern | Approach |
|---|---|
| Logging | One `Logger` interface, backends for TensorBoard / W&B / CSV. Per-step timing stats are logged by default |
| Checkpointing | Modules, optimizers, counters, schedule position, buffer (memmap makes this cheap). Resume must be exact, since runs last days |
| Reproducibility | Seeds everywhere; noted that the real game is not deterministic |
| Testing | Pure ops unit-tested on tensors; pipeline tested on `MockEnv`; presets validated on Atari; extractors tested on recorded footage |
| Performance | AMP, channels-last, `torch.compile` are options on the model and optimizer rule, not baked in |

## 12. Proposed layout and milestones

```
src/hollow_knight_rl_plus/
  core/        types, keys, registry, pipeline, context, events
  ops/         pure functions: returns, projections, losses, augmentation
  nn/          encoders, cores, heads, layers
  components/  prepare / targets / losses / optimize / after steps, selectors
  data/        schema, buffers (torchrl-backed), episode files, datasets, demo recorder
  envs/
    hk/        capture, input, signals, reset, scenarios, codecs
    sim/       realtime wrapper, replay env, mock env
    wrappers/  generic Gymnasium wrappers
  algos/       presets and custom Algorithm subclasses
  runners/     collector, learner, runner, schedules, evaluator
  utils/       logging, checkpointing, timing
configs/       Hydra groups
tests/
```

| Milestone | Content | Why in this order |
|---|---|---|
| M0 | Spikes: capture latency and occlusion, input reliability and focus needs, HUD signal extraction, reset loop running unattended for an hour, **soul-gain hit proxy measured against ground truth (mod HP bar or hand-counted hits) on recorded fights**, which informs the Route A / B choice | Riskiest unknowns; cheap to test; decide §13 questions |
| M1 | Core pipeline, buffers, DQN → Rainbow on Atari, matching reference curves | Proves the abstractions with no game in the loop |
| M2 | `HKEnv`, episode files, `EpisodeBoundary` schedule, Rainbow on one boss | First end-to-end result |
| M3 | PPO preset on Atari, then HK | Second family; tests that the stages generalize |
| M4 | Datasets, demo recorder, BC / CQL, offline → online | Offline family; reuses all data logged since M2 |
| M5 | Data-efficient tricks, hybrid action codecs, async schedule, world models | Driven by results |

## 13. Open questions

1. **Boss-damage signal (undecided).** Route A, a signal-reading mod such as an HP bar, is acceptable in principle; Route B is vanilla-only (soul proxy, learned hit detector). See §5.3. To settle: which route supplies training rewards, whether a mod may be used only for validation and labels, and whether audio capture is an acceptable fallback. The M0 measurement of the soul proxy is the main input.
2. **Continuous actions.** Is "continuous" meant as hold durations (as assumed here), or is a virtual gamepad stick expected even though speed is not analog?
3. **Input device.** Keyboard `SendInput` (simple, hijacks the keyboard, needs focus) or virtual gamepad (driver install, keyboard stays free)?
4. **Decision rate.** Low rates (~5–8 Hz) with explicit timed actions, or 15–30 Hz with held-button actions?
5. **Machine.** Is the game machine dedicated during training? One GPU serving game, inference and learner is fine for `EpisodeBoundary`, tight for `Async`.
6. **Scenarios.** Hall of Gods on a completed save, starting with which bosses?
7. **Config system.** Hydra YAML as proposed, or typed Python configs?
8. **TensorDict as the batch contract.** It is the one library choice that touches every component. Acceptable?

## 14. References

- Prior HK / game RL: [OC-STORM, arXiv 2501.16443](https://arxiv.org/abs/2501.16443) · [Xia project page](https://qianjun-xia.github.io/projects/hollowknight) · [DSLE, arXiv 2608.09902](https://arxiv.org/abs/2608.09902)
- Real-time RL: [Staggered asynchronous inference, arXiv 2412.14355](https://arxiv.org/abs/2412.14355) · [Delays in RL, arXiv 2309.11096](https://arxiv.org/abs/2309.11096)
- Algorithms: [BBF, arXiv 2305.19452](https://arxiv.org/abs/2305.19452) · [EfficientZero, arXiv 2111.00210](https://arxiv.org/abs/2111.00210) · [EfficientZero V2, arXiv 2403.00564](https://arxiv.org/abs/2403.00564) · [MR.Q, arXiv 2501.16142](https://arxiv.org/abs/2501.16142)
- Libraries: [TorchRL docs](https://docs.pytorch.org/rl/stable/index.html) ([data](https://docs.pytorch.org/rl/stable/reference/data.html), [objectives](https://docs.pytorch.org/rl/stable/reference/objectives.html)) · [TorchRL paper, arXiv 2306.00577](https://arxiv.org/abs/2306.00577) · [Tianshou](https://github.com/thu-ml/tianshou) · [windows-capture](https://pypi.org/project/windows-capture/) · [vgamepad](https://pypi.org/project/vgamepad/)

Not verified in this investigation, stated from general knowledge: details of methods listed in §3.3 without a link; WGC behavior with occluded windows; ViGEmBus maintenance status; whether Hollow Knight accepts input while unfocused. M0 covers the ones that matter.
