# 01 — Data contract

Every component exchanges data as a `tensordict.TensorDict`. This document fixes the key namespace, how keys are declared and checked, and the shapes data has at each point.

## 1. Keys

A key is a tuple of strings (TensorDict nested key). In docs and config it is written with `/`: `signals/player_hp` = `("signals", "player_hp")`.

```python
Key = str | tuple[str, ...]          # normalised to tuple[str, ...] internally
```

### 1.1 Reserved top-level namespaces

| Namespace | Written by | Meaning |
|---|---|---|
| `obs` | env | Observation. A nested TensorDict when an env has several (e.g. `obs/pixels`, `obs/last_action`); a plain tensor is allowed for single-observation envs and is normalised to `obs/pixels` by the env adapter |
| `action/*` | actor (selector) | Agent-space action, fields defined by the codec's `action_spec`. **Always nested**, even with one field (e.g. `action/index`) |
| `reward` | env (default) or `RewardFn` step | Scalar reward that **arrived with** this record's observation (§4.1). Recomputable |
| `terminated`, `truncated` | env | Gymnasium semantics, aligned like `reward`: true on the record whose observation is the final one (§4.1) |
| `valid` | env, sinks | False for records the watchdog invalidated; may be set retroactively (§4.4) |
| `is_init` | env adapter | True on the first step of an episode; drives recurrent state resets |
| `episode_id`, `t` | collector | Trajectory identity and index within the episode |
| `signals/*` | env (signal sources) | Raw signals from any source: mod, pixel, clock, input, derived (02 §5.1) |
| `events/*` | env | Discrete events detected this step (`events/win`, `events/death`, `events/hit_landed`, …) as bool/int |
| `input/*` | env | What was actually sent: encoded button timeline, axis values, send latency |
| `time/*` | env, collector | Timestamps (capture, decision, send), overrun flag |
| `behavior/*` | actor | Whatever the acting policy emitted that learning may need: `log_prob`, `value`, `epsilon`, `policy_version`, distribution params |
| `state/*` | actor | Recurrent state *before* this step (optional; stored when a method needs stored-state replay) |
| `next_state/*` | model core modules | Recurrent state *after* this step; the actor copies it to `state/*` for the next step (04 §1.1) |
| `mask/*` | env, sampler, prepare steps | Masks: `mask/action` (legal actions at this record); `mask/observed` (the window element is a real record, not padding); `mask/valid_action` (the record's action is real, false on final records); and `mask/loss/<step>` (whether this position may contribute to losses; one leaf per prepare step that restricts positions, §4.2) |
| `info/*` | sampler, buffer, after steps | Sampling metadata: `info/index` (storage index per element, `−1` for padding), `info/priority_weight`; `info/priority` (new priorities sent to `DataSource.feedback`) |
| `pred/*` | model modules | Module outputs during learning (`pred/q`, `pred/logits`, `pred/value`, `pred/latent`) |
| `bootstrap/*` | prepare steps | Per-transition quantities that value targets consume (§4.2): `bootstrap/reward` (discounted reward sum up to the bootstrap point), `bootstrap/discount` (factor applied to the bootstrap value, 0 after termination), `bootstrap/offset` (index distance to the bootstrap observation) |
| `target/*` | target steps | Bootstrap targets (`target/q`, `target/return`, `target/advantage`) |
| `loss/*` | loss steps | Scalar losses; every key under `loss/` is summed by the default optimize rule unless the rule says otherwise. Stored in the unbatched `ctx.scalars`, not in the `[B, T]` batch (05 §3) |
| `metric/*` | any step | Scalars to log; never back-propagated. Stored like `loss/*` |
| `aux/*` | any step | Free namespace for tricks to pass intermediate data between their own steps |
| `extra/*` | env hooks | Free persisted namespace for env hooks (e.g. a path to native-resolution video, debug overlays) |

Rules:

- Env-written and actor-written namespaces are **persisted**; `next_state/`, `pred/`, `target/`, `loss/`, `metric/`, `aux/`, `info/` are **ephemeral** (exist only inside an update), as is `bootstrap/`.
- A new trick adds keys under `aux/<trick>/…` or a new leaf under an existing namespace. It never redefines the meaning of an existing key.
- Constant key names live in `core/keys.py`; components take key names as constructor arguments with these as defaults, so a step can be re-pointed (e.g. to run a loss on `obs_aug` instead of `obs`) without code changes.

### 1.2 Next-step data

`next_*` keys are not stored. In sampled windows the next step is the next index along `T`. Steps that need "next observation" read `obs[:, t+1]`. A one-step transition batch is a window with `T = 2` plus whatever frame stacking adds.

## 2. Specs

Each producer declares a spec for what it writes: shape (excluding batch dims), dtype, and for actions the domain.

**Decision:** the framework defines its own small spec classes in `core/specs.py` (estimated ~500 lines plus ~300 lines of tests). Metadata is part of every spec, so no side table has to be kept in sync. Converters at the boundaries handle third-party code: `to_gymnasium()` / `from_gymnasium()` for env spaces (Atari, wrappers) and `to_torchrl()` for the few torchrl modules that take a spec. torchrl buffers and functional estimators need no specs.

```python
@dataclass(frozen=True)
class Meta:
    provenance: str = "framework"     # open set: "mod", "pixel", "clock", "input", "derived", "agent", "framework", later "audio", …
    privileged: bool = False
    unit: str = ""
    description: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)   # free-form, for tricks and tools

class Spec(Protocol):                 # leaves and composites
    shape: torch.Size                 # excludes batch dims
    dtype: torch.dtype
    meta: Meta
    def zero(self, batch: torch.Size = ..., device=None) -> Tensor | TensorDict: ...
    def rand(self, batch: torch.Size = ..., generator=None, mask=None) -> Tensor | TensorDict: ...
    def contains(self, value) -> bool: ...                       # validity check (tests, debug mode)
    def compatible(self, required: "Spec") -> CompatResult: ...  # used by the build-time validator (§5)
    def with_meta(self, **changes) -> "Spec": ...
    def to_dict(self) -> dict: ...                               # persisted in episode / dataset metadata
    @classmethod
    def from_dict(cls, d: dict) -> "Spec": ...
```

`compatible()` returns `CompatResult(ok: bool, reasons: tuple[str, ...])`; the validator puts the reasons into its error message.

- `provided.compatible(required)` asks whether a produced spec satisfies a requirement: equal rank and dtype, each dimension equal or `-1` in the requirement (a wildcard; such constraint specs cannot be sampled), and the provided domain inside the required one. A required `Unbounded` accepts any leaf class; otherwise the classes must match. Composites check every required leaf and ignore extra keys. `Meta` is not part of compatibility; the validator checks privilege separately.
- Specs are immutable; `Composite.set`, `delete`, `select`, `merge` and `with_meta` return new specs. `to_dict()` names the class, and subclasses register themselves by class name, so plugin spec classes persist without extra code.

| Class | Domain |
|---|---|
| `Unbounded(shape, dtype)` | any value |
| `Bounded(shape, low, high, dtype)` | box; also durations of hybrid actions |
| `Categorical(n, shape=())` | integer in `[0, n)`; optional mask key for legal actions |
| `MultiCategorical(nvec)` | factored discrete (e.g. `FactoredButtons`) |
| `Binary(shape)` | flags and events |
| `Composite({name: Spec})` | nested keys; leaf iteration, get/set by `Key`, merge |
| `Conditional(selector: Key, branches: {value: Spec})` | fields that exist only for some value of another field, e.g. the duration that belongs to the chosen action type of a hybrid action. `selector` names a sibling field; every branch has one shape and dtype (one stored tensor); rows whose selector value has no branch hold zeros. Implemented in M4; the built-in codecs use the per-type `Bounded(N)` layout of 02 §4 instead |

Rules:
- Every module except `core/specs.py` and the converters uses these classes only, never torchrl or Gymnasium spec types.
- Metadata flows through the validator (§5): a derived key's `privileged` flag is the OR of the flags of the keys its producer requires. There is no opt-out for producers: `reward`, `bootstrap/*`, `target/*` and anything else computed from privileged signals is privileged. This costs nothing in learning (privilege only restricts the acting path, §5 step 6) and blocks leaks such as a policy that takes the last reward as an input feature.
- The single declared exception is the **episode boundary**: `terminated`, `truncated` and `is_init` are non-privileged even when a termination rule reads mod events, because the end of a fight is visible on screen. Acting-time steps need them (frame stacking and recurrent resets respect `is_init`).
- New spec classes may be added; existing ones change only by adding optional fields.

| Producer | Declares |
|---|---|
| Env | `record_spec` (everything a record may contain: `obs`, `signals/*` with `provenance` and `privileged` in each leaf's `meta` (08 §5), `events/*`, `input/*`, `time/*`, `extra/*`) and `action_spec`; both are available from `describe(cfg)` before construction (07 §2) |
| `ActionCodec` | `action_spec` (the env forwards it) |
| Model module | output keys and shapes as a function of input specs |
| `Step` | `provides` with specs; `requires` with optional spec constraints |
| `DataSource` | the spec of the windows it returns |

## 3. Shapes

| Where | Batch dims | Example |
|---|---|---|
| Env → actor (collection) | `[1]` | `obs/pixels: [1, C, H, W]` |
| Step record into sinks | `[1]` | one row per env step |
| Storage | `[N]` flat, trajectory-ordered | — |
| Sampled window | `[B, T]` | `obs/pixels: [B, T, C, H, W]`, `mask/observed: [B, T]` |
| Imagined rollouts (model-based) | `[B, H]` | same keys, plus `info/imagined = True` |

Frame stacking is not stored; a `StackFrames` prepare step builds `[B, T, k·C, H, W]` from the window, respecting episode boundaries via `is_init` (earlier frames of a new episode are filled per config: repeat first frame or zeros). Positions without enough past context in the window get `mask/loss = False`; §5 sizes windows so that the positions a program trains on always have it.

## 4. Step record

The collector writes one record per env step to every sink. Required keys: `obs`, `action/*`, `reward`, `terminated`, `truncated`, `valid`, `is_init`, `episode_id`, `t`. Everything else (`signals`, `events`, `input`, `time`, `behavior`, `state`, `mask`) is present if produced. The terminal observation is stored as its own record with `action` filled by a spec-default ("no action") and `mask/valid_action = False`.

### 4.1 Alignment (binding)

A record groups everything that is known **at one observation**, plus the decision taken there:

| Record `t` holds | Meaning |
|---|---|
| `obs`, `signals/*`, `events/*`, `time/*` (capture) | Observed at tick `t` |
| `reward`, `terminated`, `truncated` | What **arrived with** observation `t`, i.e. the result of `action` at `t-1`. On `is_init` records: `reward = 0`, both flags false |
| `action/*`, `behavior/*`, `state/*`, `input/*`, `mask/action` | Chosen or sent **at** tick `t`, after observing it |

So the transition taken at `t` is `(obs[t], action[t]) → (reward[t+1], terminated[t+1], truncated[t+1], obs[t+1])`, all inside one window of length 2. An episode of `n` decisions has `n + 1` records; the last has `terminated` or `truncated` set and a placeholder action with `mask/valid_action = False`. `RewardFn` follows the same rule: `reward[t] = f(record[t-1], record[t])` (02 §5.2).

This is the "reward arrives with the observation" convention. It differs from torchrl's `("next", "reward")` layout; the converters at the boundary (§2) translate when torchrl objectives are wrapped (05 §2.1).

### 4.2 Bootstrap quantities

Value targets never read `reward` or the done flags directly. A prepare step (`NStepReturn(n, gamma)`, with `n = 1` for one-step methods) writes `bootstrap/reward`, `bootstrap/discount` and `bootstrap/offset` for each position `t`, accumulating rewards `reward[t+1 … t+m]` with `m ≤ n` and stopping at the first record `j` that ends the episode:

| Case within the horizon | Result at position `t` | `mask/loss` |
|---|---|---|
| No episode end, `n` future records present | `m = n`, bootstrap from `obs[t+n]`, `discount = γⁿ` | true |
| `terminated` at `j` | `m = j − t`, `discount = 0` (no bootstrap) | true |
| `truncated` at `j` with a valid final record | `m = j − t`, bootstrap from `obs[j]`, `discount = γᵐ` (time limits and external stops keep bootstrapping) | true |
| `truncated` at `j` with an invalid final record (§4.4) | no usable bootstrap observation | false |
| Fewer than `n` future records and no episode end (data still being collected) | horizon unknown | false |
| `mask/valid_action[t]` false (final record) or `valid[t]` false | no transition starts here | false |
| Any record in `(t, t+m]` has `valid = False` | the return crosses invalid data | false |

Each prepare step that restricts positions writes its own leaf `mask/loss/<step name>`; loss steps reduce only over positions where the AND of all leaves is true (a `loss_mask(batch)` helper in `core` computes it). Because every leaf has exactly one writer, these steps need no ordering between them (09 §6). Elsewhere in the spec, "`mask/loss = False`" is shorthand for the writing step's leaf. `GAE` and `LambdaReturn` apply the same table (truncation with a valid final record bootstraps from `V(obs[j])`). Reward shaping, n-step schedules, Munchausen terms or per-step γ (e.g. from `time/*` gaps) change these keys only, so every value target picks them up unchanged. Policy-gradient estimators read `reward` and the done flags with the same alignment.

### 4.3 Missing data inside an episode

Records keep their original `t` everywhere: in replay, in episode files and when datasets are materialised. Records are never dropped from the middle of an episode to close a gap, because joining the surviving neighbours would manufacture transitions between non-adjacent decisions. A stale record (02 §2.1) has `time/stale = True`. Any position whose reach (§5) includes a record lacking a key the step needs, or a stale observation, gets `mask/loss = False`, and samplers do not anchor trained positions there.

### 4.4 Invalid records

The watchdog may flag a problem after records of the episode were already published. It reports an interval `[t_from, end]` (`t_from` = start of the episode when the fault time is unknown). Every record in it gets `valid = False`; how that reaches stored data is the sink's job (03 §3.1). An episode ended by the watchdog stores its last record as an **invalid final record**: `truncated = True`, `valid = False`, and its observation must not be bootstrapped from (§4.2).

## 5. Key validation

At build time the pipeline builder walks every program (05-learning) in order:

1. Start from the `DataSource`'s spec.
2. For each step, check that every `requires` key exists with a compatible spec; add its `provides`.
3. Check the optimize rule finds at least one `loss/*` key, and every `after` step's requirements.
4. Derive window requirements (below) and check that the source can supply them.
5. Check capabilities (e.g. a value head cannot cover a continuous action field; a sink without axes cannot accept an analog codec).
6. Check privilege over the whole **acting path**: acting modules (`model.acting`), acting-time prepare steps (04 §4.1), `ObsPipeline` transforms, the action selector, and the codec's `decode()` and `mask()` (through `requires_signals`, 02 §4) may not require a privileged key, directly or through a derived key (including `mask/action` when it is derived from privileged signals, and `reward`, which inherits privilege from its inputs). `allow_privileged_acting` overrides this for oracle baselines and debugging, and is written into run metadata (08 §5). Reward functions, termination rules, learning-only modules and the watchdog are outside the acting path and may read privileged keys.

**Window margins.** A step declares how far around a position it reads each required key: `reach: {key: (past, future)}`, with `context` / `lookahead` as the default for keys not listed. Examples: `StackFrames(k)` reads `obs/pixels` with `(k − 1, 0)`; `NStepReturn(n)` reads `reward` and the done flags with `(0, n)`; a Q target reads `bootstrap/*` with `(0, 0)` and the stacked observation with `(0, n)` because it bootstraps from `obs[t + offset]`. Margins of keys in the source are `(0, 0)`. The validator computes, for every produced key, `margins(out) = max over required keys k of (margins(k) + reach(k))`, adding along a chain and taking the maximum across branches. In the example, the stacked observation has `(3, 0)`; the target gets `max((3, 0) + (0, 3), (0, 3) + (0, 0)) = (3, 3)`, so one fully usable position needs a window of 7 records. The program's margins are the maximum over its loss inputs; the source window is `T = past + L + future`, where `L` (positions trained per window, config, default 1) is set by the program. Acting-time steps must have `future = 0` (04 §4.1).

The validator checks that every required key is present (and meets its constraint) before it asks a step for its reach, so a step may derive its reach from the specs of its inputs (05 §2). Errors name the step, the stage and the missing key, and list which steps could provide it, e.g.:
`after.priority (UpdatePriorities) requires aux/td_error; no step provides it. Providers known in registry: TDLoss, CategoricalTDLoss.`

The same validator runs on collection: the actor's `requires` vs the env's observation spec, the selector vs the codec's `action_spec`.
