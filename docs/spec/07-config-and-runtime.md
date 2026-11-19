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
  env/frames/               mod (ModFrames, mod frame share), wgc (WgcFrames, window capture): env/frames=wgc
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

**Decision (2026-11-18):** checkpoints are an event hook, `hooks.checkpoint` (06 §6), and resume assumes the config is unchanged.

- **When.** Every `every` of a run-wide counter, default `{updates: 1000}` (all programs' learner updates, the usual deep-learning practice; also `updates.<program>`, `env_steps`, `episodes`, `wall_s`; `phase.*` is refused, it restarts every phase), checked after each update; at the end of the run; and when it fails (`run_failed`: an error or Ctrl+C). The newest `keep` (default 3) by update count are kept. Without a run directory (library use) nothing is saved.
- **What.** `<run dir>/checkpoints/ckpt-<updates>.pt`: model, target networks, optimizers, stateful steps (by program and step name), counters (schedule position and wall time included), the driver's progress in the current phase (its episodes so far and the fractional updates a replay ratio carries), the learner's weights version (versions keep counting across a resume), RNG states (torch, CUDA, the actor's; the algorithm's own, such as update loops' and learning steps', are in its state). There is no format version or compatibility handling: a checkpoint is read by the code that wrote it. The newest checkpoint also has `ckpt-<updates>.replay.pt` with every replay buffer's storage, writer and sampler state (saved after an update or when the run stops, never mid-write); older checkpoints keep only the learner, so a run holds one replay copy on disk. `replay: false` saves only the learner.
- **Frozen config.** `hkrl train` writes the composed config to `<run dir>/config.yaml` before it starts. `hkrl resume <run dir>` builds from that file, loads the newest checkpoint (the only one with the replay, so a run resumes only from it; older ones serve `hkrl eval`) and continues the schedule inside the saved phase, in the same run directory: the phase's `on_enter` actions do not run again, and its summary (e.g. `eval/return_mean`) covers its episodes from before and after the resume. An episode in progress at the save is not resumed; the next one starts fresh. Nor is an on-policy rollout in progress (`Algorithm.after_load`, 05 §5): PPO collects a fresh rollout. There are no compatibility checks: the config and the code are assumed unchanged. A deliberate change (a bug fix) is made by editing `config.yaml` by hand.
- **Evaluation.** `hkrl eval <run dir> [checkpoint]` loads a checkpoint's learner (not its replay) and plays only the schedule's evaluation phases (`collect.mode: eval`), without learning; results go to `<run dir>/eval-<checkpoint>/`.
- The game is not deterministic, so resumed trajectories differ; counters and schedule position are exact. Checkpoints need the `SyncDriver` (the `AsyncDriver`'s learner state lives in its own process); the hook refuses to build otherwise.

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
