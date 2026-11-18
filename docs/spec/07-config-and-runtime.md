# 07 — Config and runtime

## 1. Configuration

Hydra 1.3 with structured configs.

- Every component's config is a dataclass registered in Hydra's `ConfigStore` under its group, with `_target_` pointing at the class.
- **Decision:** component configs are generated with [hydra-zen](https://pypi.org/project/hydra-zen/) (`builds(Class, populate_full_signature=True)`; 0.17.2 at the time of writing). Constructor signatures, with type hints and defaults, are the single source of truth; adding a component never requires a hand-written config class. Registration is one call per component (`store(builds(...), group=..., name=...)`), done in the component's module or a per-package `configs.py`.
- The top-level run config (`RunConfig`: seeds, device, output dir, defaults list, `allow_foreground`, `allow_privileged_acting`, and the output-only `plugins` record of 09 §3.1) is a hand-written dataclass, because it is the stable surface users read first.
- hydra-zen is used for config generation and storage only; instantiation goes through Hydra's `instantiate` so plain `_target_` YAML from outside the package keeps working.
- YAML files in `src/hollow_knight_rl_plus/conf/` (shipped in the wheel, loaded as `pkg://hollow_knight_rl_plus.conf`) are presets over those schemas.
- **Where typing applies.** `RunConfig` and other fixed-shape nodes are structured configs, so misspelled fields there fail during composition. Every named collection (stages, `model.modules`, signal sources, reward terms, hooks, …) and every slot whose implementation is chosen by config is an **untyped** dict at composition time: its entries carry reserved fields (`_after_`, `_before_`, `_order_`, `_enabled_when_`, `acting`; on programs also `supports` and `stage_kinds`, which the builder and `PipelineAlgorithm` read) that no constructor accepts, and their `_target_` may be a short name that Hydra cannot resolve. The builder strips the reserved fields, resolves the target (09 §3.3), and then checks each entry against the hydra-zen schema stored for that target in the registry (or the constructor signature for unregistered dotted targets). A misspelled field therefore fails in `hkrl check`, before anything runs, with the entry's config path.
- **As implemented in M1.** The builder (`runners/build.py`) checks each entry's fields against the constructor signature of its resolved target, which gives the same "misspelled field fails in `hkrl check` with its config path" guarantee without stored schemas. hydra-zen `ConfigStore` registration is deferred until a slot needs selectable `group/name` configs; `RunConfig` is the plain `conf/run.yaml` until its fields settle. Both are additive.
- **Derived values.** Values only the env knows (e.g. the action count) are written by the builder into the output-only `env_info` node after the env is described (07 §2 step 4); presets reference them by interpolation (`num_actions: ${env_info.num_actions}`), so a model never repeats what the env declares.
- `_target_` may point outside the package, so user code plugs in without registration. Short names (`_target_: Replay`) resolve through the registry, which built-ins and plugins fill the same way (09 §3); the registry also powers error messages that suggest providers (01 §5).
- Plugins and users add config directories to the search path (09 §3.2), so new options in any group below need no change to the package.

### 1.1 Config groups

```
conf/
  run.yaml                  top-level: seeds, device, output dir, defaults list (plugins recorded, 09 §3.1)
  env/                      hk, atari, mock, replay
  scenario/                 per fight (window, HUD regions, reset machine, bindings, masks)
  frame_source/             wgc, replay
  input/                    xinput_pad, mod_socket, foreground_keyboard, null
  mod/                      helper-mod connection and feature flags (08)
  clock/                    realtime, step_locked, accelerated
  reset/                    mod, pixel_machine
  codec/                    macro_discrete/*, factored_buttons/*
  signals/                  signal-source sets (mod, pixel, clock, input, derived)
  reward/                   reward functions as weighted term sets
  obs/                      observation pipelines
  model/                    full models; model/modules/* for parts
  algo/                     presets (05 §6)
  trick/                    patches (05 §7)
  buffer/                   storage + writer + sampler combos
  schedule/                 phase templates and runs
  driver/                   sync (async later)
  hooks/                    logging, eval, checkpoint, video
  logger/                   tensorboard, csv
  acceptance/               milestone acceptance checks with per-run thresholds (00 §6)
  experiment/               `# @package _global_` bundles of group choices and overrides (e.g. atari_sanity)
```

A `hkrl train` run directory holds `metrics.csv` (long format: `phase, env_steps, episodes, updates, key, value`, one row per metric value, appended while running), `resolved.yaml` (the patched, resolved config) and `result.json` (final metrics).

## 2. Patching rules

- Every named collection (stages, modules, signal sources, reward terms, hooks, …) is a dict, so CLI and trick files can add, replace or null any single entry; ordering follows 09 §6.
- Tricks use the patch format of 09 §5 (path globs, conditions, conflicts), applied by the builder after Hydra composition.
- `run.yaml` records `+trick` choices and plugins; the resolved config and the list of applied patches are saved with each run.

Build sequence:

1. **Load plugins** (09 §3.1): registry, config schemas, search path.
2. **Compose** with Hydra.
3. **Patch schema-defining paths**: apply trick patches whose `at` lies under `env.`, `algo.programs.*.source` or a selector slot (config conditions only; 09 §5).
4. **Describe schemas**, a pure pass with no constructed objects (exception in M1: Gymnasium-backed envs can only report their spaces by probing the env factory once; the adapter keeps no handle, and the resulting env object is the one constructed in step 7, so it is still constructed once): the env's record spec and each program's source spec come from class-level `describe(cfg, ...)` functions (below). Nothing is instantiated.
5. **Patch the rest**: apply the remaining trick patches with every `when` condition available (09 §5). These patches may not touch `env.*`, `algo.programs.*.source` or the selectors; doing so is a build error. The builder enforces it by comparing every schema-defining subtree before and after this pass, which also catches parent-path patches and `fn` tricks. Conditions are therefore evaluated once, against the schemas of step 4, and never re-evaluated.
6. **Resolve and check entries**: strip reserved fields, resolve short `_target_`s, check fields against schemas (§1).
7. **Construct** everything once, in dependency order: env, buffer, model, data sources, actor, algorithm, runner. Constructors of every component do no I/O: no window lookup, no socket, no device, no file handles. Those happen in `open()`, at run start. This is a binding rule for all components, so building is cheap and side-effect free. The constructed env's `record_spec` and each source's `spec` must equal what step 4 described; a mismatch is a bug in that component's `describe` and fails the build.
8. **Validate** the key graph, specs, privilege and capabilities (01 §5), and resolve stage order (09 §6).
9. **Open and run**: `open()` on env parts and sinks, then the driver.

Schema description: env parts and data sources provide `describe` as a classmethod over their config, with the specs of their inputs passed in:

```python
class EnvAdapter(Protocol):
    @classmethod
    def describe(cls, cfg: DictConfig) -> Composite: ...                     # record spec, from the parts' configs

class DataSource(Protocol):
    @classmethod
    def describe(cls, cfg: DictConfig, env_spec: Composite, sources: Mapping[str, Composite]) -> Composite: ...
# BufferSource: env record spec plus info/*; MixtureSource: keys common to its parts plus info/source;
# DatasetSource: the manifest's stored spec; ImaginationSource: the latent spec declared in its config.
```

`hkrl check` runs steps 1–8 and prints the patched config, the applied patches and the resolved pipeline; nothing touches the game or the GPU.

## 3. Logging

`MetricWriter` (buffered, cheap to call from steps) → `Logger` → backends (TensorBoard and CSV in v1). Namespaces mirror keys: `loss/*`, `metric/*`, `env/*`, `time/*`, `eval/*`. Per-step timing (capture age, decision latency, send latency, overruns) is logged by default because it is the first thing to break on a shared PC.

## 4. Checkpointing

A checkpoint contains: model, target networks, optimizers, AMP scaler, stateful steps (keyed by their config path, e.g. `algo.programs.main.stages.prepare.reward_norm`, so adding or removing a trick on resume loads everything else and reports what was missing or extra), counters, schedule position, RNG states, replay (see below), and the resolved config. **Replay in checkpoints.** A mutable ring buffer cannot be referenced, because it keeps being overwritten after the checkpoint. `buffer.checkpoint` selects one of:

| Mode | Behaviour |
|---|---|
| `snapshot` (default) | Storage contents plus writer and sampler state are copied into the checkpoint at a consistent point (collection paused). For memmap storages the files are copied; cost scales with buffer size |
| `rebuild` | Nothing is stored; on resume the buffer is refilled from the run's episode files (03 §4) through the dataset path, newest first, up to capacity. Priorities restart from the default |
| `none` | Resume with empty replay |

**Compatibility on resume.** Checkpoints and episode files carry a data fingerprint: record spec (`to_dict`), codec and its config, obs pipeline config, clock mode. On resume the fingerprint is compared with the new config. Changes to learning steps are compatible. Changes to reward functions or re-runnable signal sources are compatible for programs that relabel at sample time (`RewardFromSignals` in `prepare`); a program that reads the stored online `reward` gets a resume warning naming it, because old records keep the old reward. Changes to the codec, the record spec or the obs pipeline make stored replay incompatible: resume fails unless `resume.replay` is `drop` or `rebuild` (rebuild works only if the codec can `encode` the stored inputs, 02 §4, and the obs change can be computed from the stored observations).

Resume must reproduce schedule position and counters exactly; the game itself is not deterministic, so trajectories will differ. All checkpoints carry `schema_version`.

## 5. Testing strategy

| Level | What | Where |
|---|---|---|
| Unit | `ops/` functions against reference implementations (torchrl functional estimators, hand-computed cases) | `tests/ops` |
| Contract | Every registered component passes a generic protocol test: declared keys and specs match what it actually reads and writes on a `MockEnv` batch | `tests/contracts` |
| Pipeline | Each preset × each trick in `conf/trick/` builds and runs N updates on `MockEnv` (catches wiring errors before game time) | `tests/presets` |
| Validation | Presets on a small Atari set against reference curves | scheduled, not CI |
| Env | Pixel signal sources, reset detection and obs pipeline on recorded `ReplayEnv` footage with labels | `tests/envs` |
| Architecture | Import rules of 09 §1.1 (import-linter) | CI |

The contract test is how "a trick works with every method that provides its keys" is kept true: adding a trick file automatically adds it to the preset × trick matrix. The helpers are the public `hollow_knight_rl_plus.testing` kit (09 §7), so plugins are tested the same way.
