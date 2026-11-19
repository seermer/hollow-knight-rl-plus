# 04 — Agent

## 1. Model

A model is a **named collection of keyed modules**, not a class per architecture.

```python
class KeyedModule(Protocol):            # tensordict.nn.TensorDictModule satisfies this
    in_keys: tuple[Key, ...]
    out_keys: tuple[Key, ...]
    def forward(self, td: TensorDict) -> TensorDict: ...

@dataclass
class ModelSpec:                         # from config: model.modules.<name>
    modules: dict[str, ModuleConfig]     # each: _target_ (a plain nn.Module), in_keys, out_keys, order, role tags
    acting: list[str]                    # module names run by the actor, in order
    shared: dict[str, str] = ...         # aliasing, e.g. target encoder shares weights with online encoder

class Model(nn.Module):
    blocks: nn.ModuleDict                # name → KeyedModule (`modules` would shadow nn.Module.modules())
    acting: tuple[str, ...]
    def run(self, td: TensorDict, names: Sequence[str]) -> TensorDict: ...
    def io(self, names: Sequence[str]) -> tuple[list[Key], list[Key]]: ...          # external inputs, outputs
    def describe(self, names: Sequence[str], available: Composite) -> Composite: ... # output specs, by dry run
    def initial_state(self, batch_size: torch.Size) -> TensorDict: ...    # empty TD for stateless models
    def select(self, pattern: str) -> Iterator[nn.Parameter]: ...         # by module name glob, for optimizer groups
```

- Network code (`nn/`) is plain `nn.Module`s taking tensors; keys are attached by the config (`in_keys`/`out_keys`). Layer-level tricks are constructor arguments (`linear_cls`, `norm`, `activation`, `init`, `width`).
- Input sizes are inferred: v1 networks use lazy layers (`LazyConv2d`, `LazyLinear`, `LazyNoisyLinear`), materialised by the dry run in `describe` on the model's device. Configs therefore never repeat image sizes or feature widths.
- A module may expose `output_meta` (one dict per output). Its entries go into the output specs' `Meta.extra`; for example the C51 head publishes its support there, and target and loss steps read it from the spec.
- Tricks add modules by config patch (`model.modules.spr_projector: {...}`); nothing else changes. Role tags (`encoder`, `core`, `head`, `aux`, `world_model`) let resets and optimizer groups target families of modules.
- Target networks are not part of the model spec; the learner context creates them from the module names a program asks for (05 §3).
- **Module transforms** (`model.transforms.<name>`) run after the modules are built and before optimizers exist. Each selects modules by name glob, role tag or layer type and rewraps or edits them: swap `nn.Linear` for `NoisyLinear` in heads, add spectral or layer norm, apply an init scheme, wrap for `torch.compile`. Layer-level tricks thus need neither a constructor argument nor a new architecture class.

```python
class ModuleTransform(Protocol):
    def __call__(self, model: Model) -> Model: ...     # may replace submodules in place; declares what it targets for `hkrl check`
```

### 1.1 Recurrent and sequence modules

A `core` module reads `state/<name>/*` and writes `next_state/<name>/*` (ephemeral). The actor copies `next_state` to `state` between steps and resets entries where `is_init` is true. In learning, sequence modules process `[B, T]` windows; `burn_in` steps run without gradient. Transformers with context windows use the same convention, with the window as their context. Stateless models produce no `state` keys and pay nothing.

## 2. Distributions

Policy-style heads write distribution parameters (`pred/logits`, `pred/loc`, …). A distribution factory turns them into an object with a fixed interface, which is what selectors and losses use:

```python
class ActionDistribution(Protocol):
    def sample(self) -> TensorDict: ...           # action/* fields
    def mode(self) -> TensorDict: ...
    def log_prob(self, action: TensorDict) -> Tensor: ...   # summed over fields → [B, ...]
    def entropy(self) -> Tensor: ...
    def field_log_probs(self, action: TensorDict) -> TensorDict: ...   # per-field, for losses that weight them
```

Factories are configured as `model.dist` (or a step's own `dist`); the builder passes it to every selector and policy step that does not set one, and without it they read one categorical field from their logits (M4).

| Factory | Fields | Phase |
|---|---|---|
| `Categorical` | one `Categorical` field | v1 |
| `MultiCategorical` (factored, independent) | one `MultiCategorical` field | v1 |
| `Composite({field: factory}, conditional=…)` | several fields; optional dependency (e.g. duration conditioned on type) | M4 (`CompositePolicy`) |
| `Beta` | bounded continuous field | M4 (`BetaPolicy`) |
| `TanhGaussian` | continuous field | later |

Value-based methods do not go through a distribution for learning; their selectors read `pred/q`. For hybrid value methods (P-DQN family) the selector and target steps read both `pred/q` and a parameter head; these are additional steps, not changes to existing ones.

## 3. Action selectors

```python
class ActionSelector(Protocol):
    requires: tuple[Key, ...]                     # e.g. pred/q or pred/logits
    provides: tuple[Key, ...]                     # action/*, behavior/*
    def __call__(self, td: TensorDict, ctx: ActorContext) -> TensorDict: ...
    def compatible(self, action_spec: Composite) -> bool: ...   # checked at build time
```

`ActorContext` holds counters (for schedules like ε decay), the RNG, the action spec, and the current mask.

Selectors declare `optional` inputs like steps do (05 §2). **Masks are applied only by parts that say so** (decided 2026-11-18): `Greedy`, `EpsilonGreedy`, `Uniform` and `Sample` ignore `mask/action`, as in the original Rainbow; their masked versions `MaskedGreedy`, `MaskedEpsilonGreedy`, `MaskedUniform` and `MaskedSample` (whose default policy is `MaskedCategoricalPolicy`) require it, so a run without a mask fails to build rather than silently acting unmasked. Learning has its own masked parts (`MaskedArgmax` as a target's `next_action`, 05 §8); acting and learning are chosen separately and may differ on purpose. The acting path is planned over **every selector the run uses** (the actor's default and each phase's override), so the actor's history keeps their inputs and the privilege check (01 §5 step 6) covers them; switching to a selector whose inputs were not planned is refused.

| Selector | Notes | Phase |
|---|---|---|
| `Greedy` | argmax over Q or distribution mode | v1 |
| `EpsilonGreedy(schedule)` | `schedule` is a `ScalarSchedule` over counters | v1 |
| `Sample` | samples the distribution; writes `behavior/log_prob`, `behavior/dist/*` | v1 |
| `MaskedGreedy`, `MaskedEpsilonGreedy`, `MaskedUniform`, `MaskedSample` | the same over the legal actions of `mask/action` (the codec's mask, 02 §4), which must be present | v1 |
| `Boltzmann`, `NoisyNet` resampling | — | later |
| `PerField({field: selector})` | composite actions with a different rule per field; `Sample` over a `CompositePolicy` covers hybrid policies (M4) | later |
| `Planner(model, search)` | MCTS / MPC over a world model | later (model-based) |

Scalar schedules (`ScalarSchedule`: `Constant`, `Linear`, `Cosine`, `Piecewise`, `Exponential`; named to avoid confusion with run `Schedule`s in 06) are one small reusable type, used by selectors, steps (n-step, γ, coefficients) and optimizers alike.

## 4. Actor and weight sync

### 4.1 Acting-time pipeline

Learning-time `prepare` steps (frame stacking, normalisation, last-action features) must also run when acting, with identical semantics, or the policy sees different inputs in the two places. The actor therefore runs the **same `Step` classes** over a short history:

- `ActorHistory` keeps the last `W` step records (`W = past + 1`, with `past` derived from the acting steps' `context` exactly as in 01 §5) and presents them as a `[1, W]` window, with `is_init` respected exactly as samplers do. Acting steps must have `lookahead = 0`; a step needing the future cannot be marked `acting`.
- `actor.prepare: {name: Step}` lists the acting-time steps: every `prepare` step marked `acting: true` in **every program** (e.g. `StackFrames`, but not `RewardFromSignals` or `RandomShift`), so a preset states them once. A step written in two programs (the same type and config, with no state of its own) runs once. Two different acting steps writing the same key fail the build, naming both: the actor can build one version of a key, so one program would learn from inputs the actor never makes; write different keys or make them the same. A name two programs use for different keys is qualified as `<program>.<step>`. Tricks may add acting-only steps.
- Steps used here may not read privileged keys (01 §5 step 6).

```
record → ActorHistory → actor.prepare steps → acting modules (model.acting) → selector → action/*, behavior/*, state/*
```

### 4.2 Interfaces

```python
class Actor(Protocol):
    def reset(self, batch_size: torch.Size) -> None: ...          # initial recurrent state, clears history
    def act(self, td: TensorDict) -> TensorDict: ...              # step record → action/*, behavior/*, state/*
    def load_weights(self, weights: WeightsPacket) -> None: ...
    policy_version: int

class WeightSync(Protocol):
    def publish(self, model: Model, version: int) -> None: ...    # learner side
    def poll(self) -> WeightsPacket | None: ...                   # actor side; never blocks
```

- The actor holds its own inference copy of the acting modules (same process in v1; another process later). It runs under `torch.inference_mode`, optionally with `torch.compile`, AMP and channels-last as config flags.
- `policy_version` is written to `behavior/policy_version` on every record, so off-policy corrections and analyses can tell which weights produced each step.
- **Version semantics.** A version is a publish count, not an update count. The learner holds `version` (the last published version) and `updates_since_publish`. `publish()` increments `version`, packs weights and preprocessing state (§4.3) and resets the counter, so updates between publishes never get a version of their own. Before the first collection the runner publishes the initial weights as version 0, so every record has a version the learner knows. "The learner is at version v" means `version == v` and `updates_since_publish == 0`.
- v1 sync policies: `EveryKUpdates(k)`, `AtEpisodeStart`. The async driver adds a shared-memory implementation; the protocol is unchanged.

### 4.3 State that is not weights

| State | Owner | Reaches the actor | Checkpointed |
|---|---|---|---|
| Acting module weights | Learner | `WeightsPacket.state` | Yes (model) |
| Stateful acting-time steps (running observation statistics, learned normalisers) | Learner: statistics update only from learning batches, never during acting | `WeightsPacket.steps`, keyed by config path, applied together with the weights so a packet is always consistent | Yes (stateful steps, 07 §4) |
| Recurrent state | Actor | — | No (rebuilt at resume) |

The actor's copies of stateful steps run in inference mode and never update themselves.

**Frozen snapshots.** A stateful step holds two things: the *frozen* state that its transform uses, and a separate *accumulator* that collects new statistics. Within one learner update call the transform always uses the frozen state; the accumulator is committed into the frozen state only at the end of the call, and the new state is published with the next weights. `policy_version` therefore identifies weights **and** preprocessing state together. Only the current frozen state is kept, which gives:

| Data | Preprocessing state used by the learner | Why it is correct |
|---|---|---|
| On-policy rollout (05 §4.1) | The current frozen state | The version check guarantees the rollout was collected with the current version, so the current state *is* the actor's state |
| Off-policy replay | The current frozen state, for every record whatever its `behavior/policy_version` | Replay targets are recomputed with current networks anyway; records are not reinterpreted under old statistics |

A method that needs historical representations (e.g. importance ratios against old `behavior/log_prob` in V-trace or Retrace) opts in with `retain_preprocessing_snapshots: N`: the learner keeps the last `N` committed states keyed by version (statistics only, small), and steps look them up by `behavior/policy_version`. Records whose version is no longer retained get `mask/loss = False` for those steps. Without the opt-in, the validator rejects steps that require `behavior/*` on replay that may hold more than one version.

**Weights changing mid-episode** (recurrent models only; stateless models apply packets at any time). Config `actor.recurrent_on_sync`:

| Value | Behaviour |
|---|---|
| `defer` (default) | Packets that arrive mid-episode are applied at the next episode start |
| `keep` | Apply now and keep the hidden state produced by the old weights; `behavior/policy_version` changes mid-episode |
| `recompute` | Apply now and rebuild the hidden state by running the new weights over `ActorHistory` (requires `W ≥ burn_in`); not implemented in v1 |
