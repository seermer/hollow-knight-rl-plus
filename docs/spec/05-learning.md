# 05 — Learning

This layer carries requirement R5: a small trick should be one component plus a config patch, usable by every method that provides the keys it needs.

## 1. Hierarchy

```
Algorithm                      (PipelineAlgorithm by default; any subclass may hand-write update())
 └─ programs: {name: Program}  run in order on each learner call
     ├─ source   : DataSource
     ├─ loop     : UpdateLoop          how many batches, epochs, pre-passes
     ├─ stages   : {name: Stage}       ordered; default set below
     │    prepare  : {name: Step}      no-grad batch transforms
     │    forward  : {name: Step}      module evaluations (online, with grad)
     │    targets  : {name: Step}      no-grad bootstrap targets
     │    losses   : {name: Step}      write loss/<name>
     │    optimize : OptimizeRule      loss/* → parameter updates (§4)
     │    after    : {name: Step}      hooks after each optimisation step
     └─ stage_order: [names]           default [prepare, forward, targets, losses, optimize, after]
```

The six stages are a default, not a fixed schema. A program may insert a stage (e.g. `regularize` between `losses` and `optimize`) or drop one by editing `stage_order`; a `Stage` declares only whether it runs under `no_grad` and whether it may write `loss/*`. The six built-in names have fixed kinds (`prepare` and `targets`: no grad, no losses; `forward`: grad, no losses; `losses`: grad, losses; `after`: no grad, no losses; `optimize` is the rule). Any other stage name must be declared in the program:

```yaml
stage_kinds:
  pre:       {no_grad: true,  losses: false}
  minibatch: {no_grad: true,  losses: false}
  regularize: {no_grad: false, losses: true}
```

A stage in `stage_order` with neither a built-in name nor an entry in `stage_kinds` fails the build. Tricks normally add steps to existing stages; a new stage kind is for the rare trick that needs a new grad/no-grad boundary.

Program-level fields besides the hierarchy above: `supports` (capability tags, §7.1) and `stage_kinds`. Most methods have one program (`main`). Model-based methods have several (e.g. `world_model` sampling replay, then `behavior` sampling an `ImaginationSource` built on the world model). Auxiliary objectives normally live inside the main program as extra loss steps; a separate program is only needed when they use a different data source or optimizer schedule.

The `forward` stage is new compared with the draft: it makes "run the online network on these keys" an explicit, replaceable step, so tricks such as augmentation-consistency or self-predictive losses can request additional forward passes without editing a loss.

## 2. Step

```python
class Step:                             # base class in core/learning.py
    name: str                           # set by the pipeline from the stage entry's name
    requires: Mapping[Key, Spec | None] # keys read, each with an optional spec constraint; a key covers its subtree
    optional: Mapping[Key, Spec | None] # keys read when present (mask/action, time/stale); validated only if present
    provides: tuple[Key, ...]           # keys written; required and provided = modified in place
    context: int = 0                    # default past records read before a position (01 §5); burn-in counts here
    lookahead: int = 0                  # default future records read after a position
    reach: Mapping[Key, tuple[int, int]] = {}   # per-key (past, future) where it differs from the defaults
    burn_in: int = 0                    # of `context`, the part run without gradient (sequence modules)
    modules: tuple[str, ...] = ()       # model modules this step reads (online)
    target_modules: tuple[str, ...] = ()# modules it needs target copies of; the context creates them
    def bind(self, model: ModelInfo) -> None: ...                 # optional; before ordering, for model-derived keys
    def describe(self, available: Composite, model: ModelInfo) -> Composite: ...   # specs of `provides`
    def reach_of(self, key: Key, available: Composite) -> tuple[int, int]: ...     # default: reach/context/lookahead
    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict: ...
    def state_dict(self) -> dict: ...   # optional, for stateful steps (running stats, schedules)
```

- `describe` returns the specs of everything in `provides`, given the specs available before the step. It is called once while the program is built, and it may record what it derives there: `CategoricalTarget` reads the C51 support from the head's output spec, so the support is configured once, on the head.
- `reach_of` may derive a margin from specs instead of from config. `NStepReturn` declares `bootstrap/offset` as `Bounded(0, n)`, and `CategoricalTarget` reads observations up to that bound ahead. So `n` is set once, on `NStepReturn`.
- `optional` inputs exist only in some envs or runs. A present optional key is validated exactly like a requirement (constraint, window margins, privilege, ordering); an absent one is skipped, and the step must work without it. `StackFrames` and `NStepReturn` read `time/stale` this way. Masks are not optional inputs: a part that uses `mask/action` says so in its name and requires it (`CategoricalTarget` with `next_action: {_target_: MaskedArgmax}` reads it at the bootstrap record; the default `Argmax` ignores it, as in Rainbow).
- `bind(model)` lets a step whose keys depend on the model set them before stages are ordered. `Forward` takes its `requires` and `provides` from the modules' `in_keys` and `out_keys`.
- `ModelInfo` is what the builder passes to these hooks: `io(names)` (the external inputs and the outputs of a module sequence) and `describe(names, available)`. The latter is a dry run at batch size 1 that also materialises lazy layers, which is why optimizers and target copies are created only after every program is built.

Stage entries in config are dicts keyed by name. Reserved metadata fields, stripped by the builder before instantiation:

```yaml
losses:
  td:  {_target_: CategoricalTDLoss}                          # short name, resolved via the registry (09 §3)
  spr: {_target_: my_pkg.losses.SPRLoss, coef: 2.0, _after_: [td]}
  cql: null                                                   # removed
```

| Field | Meaning |
|---|---|
| `_after_`, `_before_`, `_order_` | Ordering constraints; resolved with data dependencies first (09 §6) |
| `_enabled_when_` | Counter condition, e.g. a loss that starts after N updates |
| `acting` | `true` on a `prepare` step that the actor also runs (04 §4.1); required for steps whose output acting modules read. The builder sets `Step.acting` from it; constructors never take it, so any step can be marked |
| `null` value | Disables the entry |

### 2.1 Wrapping and composition

- A step may wrap another (`Munchausen(inner=DoubleQTarget(...))`); the wrapper declares the union of keys.
- `Steps(items)` groups steps into one named slot when a trick needs several coordinated steps.
- Any `torchrl` loss module can be wrapped by `TorchRLLossStep(loss_module, key_map)` for quick experiments, at the cost of fewer insertion points. The wrapper converts the window to torchrl's `("next", …)` layout (01 §4.1) before calling the module.

## 3. Learner context

```python
class LearnerContext:
    model: Model                          # online modules
    targets: TargetNetworks               # copies by module name; created for every step's target_modules at build
    counters: CounterSnapshot             # env_steps, updates (per program), episodes, phases; read-only to steps
    source: DataSource                    # this program's source; priority feedback goes through it
    layout: WindowLayout                  # past, trained (L), future; trained_slice
    program: str
    rng: torch.Generator                  # the program's, one for the whole run (seeded from run.seed; checkpointed)
    scratch: dict                         # per-update scratch space, cleared each update
    scalars: TensorDict                   # unbatched: loss/* and metric/* of this update
    device: torch.device
```

Steps receive the context; they must not keep references to other steps. Optimizers belong to the optimize rule (`bind(model)` creates them), not to the context. AMP and a buffered metric writer join when the runner needs them.

- **Windows stay `[B, T]`.** Steps that run networks (`Forward`, value targets) compute only on the trained slice `[past, past + L)` by default and write zeros elsewhere. `loss_mask(batch, layout)` is the trained slice AND `mask/observed` AND every `mask/loss/<step>` leaf; loss steps reduce over it.
- **Scalars are not batch keys.** A `[B, T]` TensorDict cannot hold 0-dim tensors, so `loss/*` and `metric/*` are written to `ctx.scalars`. They are declared in `provides` and validated like any other key; only their storage differs. The optimize rule sums `ctx.scalars["loss"]`, and the program averages every scalar over the updates of one call into `UpdateReport.metrics`.

## 4. Update loop and optimize rule

```python
class UpdateLoop(Protocol):
    def run(self, program: Program, ctx: LearnerContext, budget: UpdateBudget) -> UpdateReport: ...
```

| Loop | Behaviour |
|---|---|
| `Replay` | For each of `budget.n` updates: sample → prepare → forward → targets → losses → optimize → after |
| `Epochs(epochs, minibatches, rollout_stages)` | On-policy lifecycle, §4.1 |
| `Sequence(burn_in)` | Like `Replay` with window/burn-in handling for recurrent modules. M3 realises it as `Replay` with `trained: L` and a `SequenceForward(modules, burn_in)` step that unrolls each window from its stored state (targets: `CategoricalTarget(sequence=true)`); no separate loop was needed |

`UpdateBudget` comes from the schedule (06): a number of updates, a time limit, or both. The loop reports what it did.

### 4.1 On-policy rollouts (`Epochs`)

Sources used by `Epochs` must also implement the snapshot protocol:

```python
class RolloutSource(DataSource, Protocol):
    def snapshot(self) -> Rollout: ...   # every committed record since the last clear, trajectory-ordered,
                                          # as [E, T_max] padded episodes with mask/observed
    def clear(self) -> None: ...
```

Lifecycle of one update call:

1. **Membership and version.** The rollout is every record committed since the last `clear()`. All records must carry the same `behavior/policy_version`, **and** the learner must be at that version (04 §4.2: it was the last one published and no update has run since). Uniform versions alone are not enough: an actor that applied a packet late would collect with an older version than the learner holds. Either mismatch fails the update unless `allow_stale_policy` is set, in which case the versions are logged.
2. **Frozen behaviour data.** `behavior/log_prob`, `behavior/value` and distribution parameters are those the actor stored; nothing recomputes them.
3. **Rollout stages** (`rollout_stages`, default `[prepare, pre]`) run once over the whole rollout, without gradient. `prepare` holds the same steps acting uses (e.g. `StackFrames`), with stateful steps using the frozen snapshot of the rollout's version (04 §4.3); statistics gathered from this rollout go to the accumulators and take effect only for the next collection. So `pre` steps such as `ComputeValues` and `GAE`, and the policy ratios in the epochs, see exactly the representation the actor saw.
4. **Epochs.** Each epoch shuffles the positions with `mask/loss = True` and splits them into `minibatches`; every such position is used exactly once per epoch. The remaining stages in `stage_order` run per minibatch. Steps that must run per minibatch (augmentation, advantage normalisation) go in a later stage, not in `prepare`.
5. **Early stop** via a flag a step sets in `ctx.scratch` (e.g. `KLEarlyStop`).
6. **Clear.** If the source has `clear_after`, `clear()` runs after the loop, including after an early stop.

```python
class OptimizeRule(Protocol):
    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict: ...   # writes metric/grad_norm etc.

class GradTransform(Protocol):              # named slot inside the default rule
    def __call__(self, groups: Mapping[str, Sequence[nn.Parameter]], ctx: LearnerContext) -> None: ...
```

The default rule is itself a small pipeline with named slots, so gradient-level tricks do not need a new rule:

```
aggregate (loss/* × weights → per-group objective) → backward → grad_transforms {name: GradTransform} → optimizer.step → lr/param schedules
```

v1: `SingleOptimizer(params="*", weights={loss: w}, accumulate)`, `GroupedOptimizers({name: (module_glob, optimizer, losses)})`; grad transforms `ClipNorm`, `ClipValue`. Later, same slot: gradient projection between losses (PCGrad), sharpness-aware steps, per-group noise. AMP and gradient scaling live in the rule.

## 5. Algorithm and escape hatch

```python
class Algorithm(Protocol):
    def build(self, model: Model, sources: dict[str, DataSource], counters: Counters) -> None: ...   # validation happens here
    def update(self, budget: UpdateBudget) -> UpdateReport: ...
    def acting_modules(self) -> Sequence[str]: ...
    def acting_steps(self) -> dict[str, Step]: ...; def acting_step_states(self) -> dict[str, dict]: ...
    def on_policy_programs(self) -> list[str]: ...   # learn only from the current policy's records (the AsyncDriver refuses them)
    def describe(self) -> list[str]: ...             # what `hkrl check` prints of the learning side
    def state_dict(self) -> dict: ...; def load_state_dict(self, sd: dict) -> None: ...   # all a resume needs, its random generators included
    def after_load(self) -> None: ...                # a checkpoint is loaded: drop what cannot continue (an on-policy rollout in progress)
```

Runners, checkpoints and the CLI use only this protocol. `PipelineAlgorithm` implements it from `programs`. A hand-written subclass may override `update()` entirely and still use the model, sources, steps, schedules, logging and checkpointing.

## 6. Presets

A preset is a YAML in `conf/algo/` setting `model`, `programs`, `actor` (selector and acting-time `prepare`, 04 §4) and the buffer requirements. Short `_target_` names resolve through the registry (09 §3). Illustrative only (values are not part of the spec):

```yaml
# conf/algo/rainbow.yaml
programs:
  main:
    supports: [obs_augmentation, q_learning]
    source: {_target_: BufferSource, sampler: prioritized_slice}
    loop:   {_target_: Replay}
    stages:
      prepare:
        frames: {_target_: StackFrames, acting: true}
        reward: {_target_: RewardFromSignals}
        nstep:  {_target_: NStepReturn}          # after reward: it requires the key reward provides; writes bootstrap/*
      forward:
        online: {_target_: Forward, modules: [encoder, q_head]}
      targets:
        q:      {_target_: CategoricalTarget, double: true}
      losses:
        td:     {_target_: CategoricalTDLoss, use_is_weights: true}
      optimize: {_target_: SingleOptimizer, grad_transforms: {clip: {_target_: ClipNorm}}}
      after:
        priority: {_target_: UpdatePriorities}
        target:   {_target_: TargetUpdate}
        noise:    {_target_: ResetNoise}
```

```yaml
# conf/algo/ppo.yaml
programs:
  main:
    source: {_target_: BufferSource, clear_after: true}
    loop:   {_target_: Epochs, rollout_stages: [prepare, pre]}
    stage_order: [prepare, pre, minibatch, forward, losses, optimize, after]
    stage_kinds: {pre: {no_grad: true, losses: false}, minibatch: {no_grad: true, losses: false}}
    stages:
      prepare:
        frames:   {_target_: StackFrames, acting: true}
      pre:                                       # whole rollout, no grad
        values:   {_target_: ComputeValues, modules: [encoder, value_head]}
        adv:      {_target_: GAE}
      minibatch:
        adv_norm: {_target_: NormalizeAdvantage}
      forward:
        online: {_target_: Forward, modules: [encoder, policy_head, value_head]}
      losses:
        policy:  {_target_: ClippedSurrogate}
        value:   {_target_: ValueLoss}
        entropy: {_target_: EntropyBonus}
      optimize: {_target_: SingleOptimizer}
      after:
        kl_stop: {_target_: KLEarlyStop}
```

```yaml
# conf/algo/dreamer.yaml (M4; stages abbreviated). The dynamics module is the actor's recurrent core.
programs:
  world_model:
    source: {_target_: BufferSource}
    loop: {_target_: Replay}
    stages:
      prepare: {prev_action: {_target_: PreviousAction, acting: true}}
      forward: {latent: {_target_: SequenceForward, modules: [wm_encoder, wm_dynamics]}, heads: {_target_: Forward, ...}}
      losses:  {recon: {_target_: ReconstructionLoss}, reward: {_target_: PredictionLoss}, cont: {_target_: ContinueLoss}, kl: {_target_: LatentKL}}
  behavior:
    source: {_target_: ImaginationSource, feature: 512, horizon: 15}
    loop: {_target_: Replay}
    trained: 15
    stages:
      forward: {heads: {_target_: Forward, modules: [ac_policy, ac_value], positions: all}}
      targets: {returns: {_target_: LambdaReturn}}
      losses:  {policy: {_target_: PolicyGradient}, value: {_target_: ValueLoss}, entropy: {_target_: EntropyBonus}}
```

## 7. Tricks

A trick is a config file in `conf/trick/<name>.yaml` (package header `trick.<name>`) holding patches, plus whatever components it needs (in the package, a plugin, or the user's own module). Patch format, globbing and conditions are in 09 §5:

```yaml
# @package trick.drq
patches:
  - at: "algo.programs.*.stages.prepare"
    merge: {augment: {_target_: RandomShift, pad: 4, keys: [obs/pixels], _order_: 100}}
    when: {source_has_key: obs/pixels, program_supports: obs_augmentation}
```

`program_supports` reads the program's declared `supports` list (§7.1). Standard PPO does not declare `obs_augmentation`, so this patch skips it; a trick that applies to no program at all is a build error (09 §5). Tricks depend only on stages, keys and `supports` tags, never on a preset's own program or step names (09 §5).

```yaml
# @package trick.spr
patches:
  - at: "model.modules"
    merge: {spr_transition: {...}, spr_projector: {...}}
  - at: "algo.programs.*.stages"
    merge:
      forward: {spr_rollout: {_target_: SPRRollout, horizon: 5}}
      losses:  {spr: {_target_: SPRLoss}}
    when: {program_supports: spr}
```

Applied by an experiment file's defaults list (`- /trick: [drq, spr]`, 09 §4); `hkrl check` shows the patched pipeline without running it.

### 7.1 Behaviour-consistent inputs

Some steps compare against what the actor computed when acting: PPO's ratio and KL against `behavior/log_prob`, importance weights in V-trace or Retrace, anything reading `behavior/*`. Their observation inputs must be the representation the actor saw, or a ratio is not 1 even for unchanged weights.

- **Acting-consistent keys.** The validator marks a key acting-consistent if it comes from the source and is transformed only by steps that also run at acting time (`acting: true`, 04 §4.1). A non-acting step that modifies the key in place (e.g. `RandomShift` on `obs/pixels`) makes it, and everything derived from it, inconsistent.
- **Rule.** A step that requires any `behavior/*` key may read only acting-consistent observation keys; otherwise the build fails, naming the step that broke consistency. This holds regardless of how the transform got there (trick, preset or CLI).
- **Declared support.** Programs carry `supports: [...]` tags (e.g. a Rainbow preset declares `obs_augmentation`). A program that wants augmentation together with behaviour-consistent losses declares an explicit strategy, e.g. DrAC-style: augmentation writes a separate key (`obs/pixels_aug`) used only by a regulariser loss, while the ratio keeps reading the consistent `obs/pixels`. Such a program declares `obs_augmentation` too, and the rule above still checks it.

## 8. Step catalogue (v1 and planned)

| Stage | v1 | Planned |
|---|---|---|
| prepare | `StackFrames`, `RewardFromSignals`, `NStepReturn`, `ToFloat`, `RandomShift`, `NormalizeAdvantage`, `NormalizeReward` | `RelabelSignals` (re-run a newer signal source on stored data), intensity aug |
| forward | `Forward(modules)` | `SPRRollout`, `ImagineRollout` |
| targets | `QTarget(double)`, `CategoricalTarget`, `QuantileTarget`, `ComputeValues`, `GAE`, `LambdaReturn` | `Munchausen`, `Retrace`, `VTrace` |
| losses | `TDLoss`, `CategoricalTDLoss`, `QuantileHuberLoss`, `ClippedSurrogate`, `ValueLoss`, `EntropyBonus`, `BehaviorCloning`; M4: `ReconstructionLoss`, `PredictionLoss`, `ContinueLoss`, `LatentKL`, `PolicyGradient` (policy losses read hybrid actions through `dist`) | `CQLPenalty`, `IQL*`, `LargeMarginLoss`, `SPRLoss` |
| after | `UpdatePriorities`, `TargetUpdate(every, tau)` (hard copy at `tau = 1`, Polyak otherwise), `ResetNoise`, `KLEarlyStop` | `PeriodicReset(modules, every, shrink_perturb)`, `ScheduleUpdate` |

Value targets read `bootstrap/reward`, `bootstrap/discount` and `bootstrap/offset`, which `NStepReturn` writes in `prepare` (01 §4.2), so any reward change or n-step schedule reaches every value-based method through the same keys.
