# 09 — Packaging and extension

How the framework fits the existing `uv` project, and the mechanics that make components plug-and-play: how code is found, how config reaches it, how tricks patch presets, and how a plugin is tested. 00 §3 lists *what* can be replaced; this document says *how*.

## 1. The uv project

The repository is a `uv` project with the `uv_build` backend and a `src/` layout (`src/hollow_knight_rl_plus/`), Python ≥ 3.12. The spec keeps that shape:

- **One distribution, one import package**: distribution `hollow-knight-rl-plus`, import package `hollow_knight_rl_plus`. `uv_build`'s defaults (`module-root = "src"`, module name from the project name) already match; no backend settings are needed.
- **Configs ship inside the package** (`src/hollow_knight_rl_plus/conf/`), not in a top-level `configs/` folder. `uv_build` puts the whole module directory into the wheel, so YAML presets are installed with the code and are reachable as `pkg://hollow_knight_rl_plus.conf` from any working directory. Other docs refer to it as `conf/`.
- **The helper mod is not a Python package.** `mods/HKRLBridge/` (C#) sits at the repository root, outside `src/`, and never enters the wheel. Its protocol schema lives there; the generated Python side lives in `src/hollow_knight_rl_plus/envs/hk/mod/protocol/`.
- **The import of `hollow_knight_rl_plus` is cheap and platform-neutral.** Windows-only or heavy dependencies (capture, virtual gamepad, ALE) are imported inside the modules that need them, so `MockEnv` tests run anywhere and a missing optional dependency fails at build time with the name of the extra to install.

### 1.1 Repository layout

```
hollow-knight-rl-plus/
  pyproject.toml            uv project; dependencies, extras, groups, entry points (§2)
  uv.lock
  .python-version           3.12
  src/hollow_knight_rl_plus/
    __init__.py             version only; no heavy imports
    core/                   keys, specs, protocols (EnvAdapter, RewardTerm, Buffer, DataSource, RolloutSource,
                            StepSink, Algorithm, …), RewardFn combinator, registry, build/validate, patches,
                            events, counters, supporting types
    plugins.py              builtin register() and load() (§3.1)
    ops/                    pure tensor math (no key names)
    nn/                     plain nn.Modules: encoders, cores, heads, layers
    agent/                  Model (keyed modules), distributions, selectors, Actor, WeightSync, scalar schedules
    components/             learning Steps (prepare/forward/targets/losses/after), grad transforms, optimize rules,
                            update loops, PipelineAlgorithm and custom Algorithm subclasses (algorithms/)
    data/                   Buffer facade (torchrl-backed), data sources, sinks, episode files, datasets, demos
    envs/
      base/                 env adapter implementation, feeds, SignalSource and termination protocols, generic sources
      hk/                   HKEnv parts: capture, input sinks, mod connection, HK signal sources, reset, codecs, scenarios
      sim/                  mock, replay, realtime wrapper
      atari/                ALE wrapper presets
    runners/                collector, learner, runner, schedules, drivers, evaluator
    runtime/                logging, checkpointing, timing, seeding
    cli/                    entry points (§4)
    testing/                public contract-test kit for plugin authors (§7)
    conf/                   Hydra YAML: presets, tricks, packaged experiment bundles (bases)
  experiments/              one file per experiment, what `hkrl train --config` runs (§4)
  tests/                    framework tests (use testing/)
  mods/HKRLBridge/          C# helper mod + protocol schema (08)
  docs/
```

Compared with the first version of this spec: `agent/` was added (Model, selectors and actor had no home); `envs/base/` holds the game-agnostic env protocols so `envs/hk/` is only Hollow Knight; `algos/` became YAML in `conf/algo/` plus `components/algorithms/`; `cli/`, `testing/` and `conf/` are inside the package.

Import rules (direct imports; checked by the import-linter contracts in `pyproject.toml`, `uv run lint-imports`):

| Package | May import |
|---|---|
| `core` | stdlib, torch, tensordict, omegaconf, hydra-core, hydra-zen (registry, patches and builder work on configs) |
| `ops` | torch |
| `nn` | `ops`, torch |
| `agent` | `core`, `ops`, `nn` |
| `components` | `core`, `ops`, `agent` (distributions, schedules). Generic reward terms live here; `RewardFn` and the data-source protocols come from `core` |
| `data` | `core`, `ops` (e.g. the sum tree behind prioritized sampling), torchrl.data |
| `envs.base` | `core` |
| `envs.sim`, `envs.atari` | `core`, `envs.base` (the generic adapter and space converters) |
| `envs.hk` | `core`, `envs.base` |
| `runners` | `core`, `data`, `agent`, `runtime`. The env adapter, algorithm and sinks are injected by the builder as `core` protocols (`EnvAdapter`, `Algorithm`, `StepSink`), so `runners` never imports `envs` or `components` |
| `cli` | anything |
| `runtime` | `core` |
| `plugins` (module) | anything inside the package except `envs.hk` (it registers by import path string for those) |
| `testing` | anything except `envs.hk` |
| nothing | may import `envs.hk` except `cli` and config `_target_`s |

The builder (`core/build`) instantiates components from config by import path, so wiring across packages never needs a static import.

## 2. pyproject.toml

Shape of the file once implementation starts (versions are placeholders; the lock decides):

```toml
[project]
name = "hollow-knight-rl-plus"
requires-python = ">=3.12"
dependencies = [            # core: enough for MockEnv, Atari-free tests, offline learning
  "torch", "tensordict", "torchrl", "gymnasium", "hydra-core", "hydra-zen", "numpy",
]

[project.optional-dependencies]
hk      = ["windows-capture; sys_platform == 'win32'", "vgamepad; sys_platform == 'win32'",
           "pynput", "msgpack"]
atari   = ["gymnasium[atari]"]
tb      = ["tensorboard"]
wandb   = ["wandb"]

[dependency-groups]
dev = ["pytest", "ruff", "pyright", "import-linter"]

[project.scripts]
hkrl = "hollow_knight_rl_plus.cli:main"

[project.entry-points."hollow_knight_rl_plus.plugins"]
builtin = "hollow_knight_rl_plus.plugins:register"      # the framework registers itself the same way plugins do

[tool.uv.sources]
torch = [{ index = "pytorch-cu132", marker = "sys_platform == 'win32' or sys_platform == 'linux'" }]

[[tool.uv.index]]
name = "pytorch-cu132"
url = "https://download.pytorch.org/whl/cu132"
explicit = true
```

- CUDA wheels come from PyTorch's index through `tool.uv.sources`, the pattern uv documents for PyTorch ([uv guide](https://docs.astral.sh/uv/guides/integration/pytorch/)). The RTX 5080 (Blackwell) needs a CUDA 12.8 or newer build. The index must carry the torch minor that the locked torchrl was built for: at the first lock, `cu128` stopped at torch 2.11 while torchrl 0.15 needs 2.15, so the project uses `cu132` (torch 2.15.0+cu132, tensordict 0.15, torchrl 0.15).
- `torch`, `tensordict` and `torchrl` are released in lockstep (torchrl ships compiled extensions built against one torch minor version). They are pinned as a set in `pyproject.toml` (`torch==X.Y.*` with the matching `tensordict` and `torchrl` minors) and upgraded together. The CUDA index serves `torch` only; `tensordict` and `torchrl` come from PyPI.
- The existing script `hollow-knight-rl-plus = "hollow_knight_rl_plus:main"` is replaced by `hkrl` (§4).
- The `dev` dependency group also installs the Atari packages (`gymnasium[atari]`, `opencv-python-headless`): tests and the M1 sanity check need them, and a plain `uv sync` removes extras that are not requested.
- **Merge gate.** `ruff` lints and formats with `line-length = 120` and its other settings at their defaults. Formatting skips `docs/`, whose code blocks are hand-aligned interface sketches. Every merge to `main` must pass `ruff check .`, `ruff format --check .` and `lint-imports` (the import rules of §1.1). The versioned hook `.githooks/pre-commit` enforces this on commits to `main`; enable it once per clone with `git config core.hooksPath .githooks`.

## 3. How components are found

Three mechanisms, all optional for the plugin author, in order of effort:

| Mechanism | What the author does | What it enables |
|---|---|---|
| **Import path** | Nothing. Write `_target_: my_pkg.tricks.MyLoss` in YAML or on the CLI | Any importable class or function is a component. Works for scripts in the working directory too |
| **Local plugin modules** | Pass `hkrl --plugins my_tricks,other ...` or set `HKRL_PLUGINS=my_tricks,other` | The module is imported before config composition; its `register()` adds short names, hydra-zen configs and config search paths |
| **Installed plugin package** | Declare an entry point in group `hollow_knight_rl_plus.plugins` | Same as above, discovered automatically when the package is installed (`uv add my-plugin`) |

```python
# what a plugin's register() receives
class PluginContext(Protocol):
    def component(self, obj: type | Callable, *, name: str | None = None, group: str | None = None,
                  provides: Sequence[Key] = (), tags: Sequence[str] = ()) -> None: ...
    def config_dir(self, path: str) -> None: ...      # "pkg://my_plugin.conf" or "file://..."
    def resolver(self, name: str, fn: Callable) -> None: ...   # OmegaConf resolver
```

- `component()` does three things: adds the short name to the registry, stores a hydra-zen `builds(obj)` config under `group/name` in the ConfigStore, and records `provides` so validation errors can suggest providers (01 §5).
- The framework's own components register through the same entry point (`builtin`), so there is no privileged internal path: anything built in can be replaced by a plugin with the same name and higher priority (later registration wins; the override is logged).
- Short-name `_target_`s: the builder resolves a `_target_` without a dot through the registry before calling Hydra's `instantiate`; dotted targets go straight to import. This lets presets say `_target_: Replay` while user code says `_target_: my_pkg.MyLoop`. §3.3 says how names are scoped.

### 3.1 Plugin bootstrap

Plugins must be loaded **before** composition, because they add the search paths and short names that composition needs. So they cannot be chosen from inside the composed config. Sources, loaded in this order:

1. Entry points in group `hollow_knight_rl_plus.plugins` (always; `builtin` first).
2. The `HKRL_PLUGINS` environment variable (comma-separated module names).
3. `hkrl --plugins a,b <command> ...` (before the command name, so Hydra never sees it).
4. In library use, `hollow_knight_rl_plus.plugins.load(["a", "b"])` before `compose`.

The loaded set, with versions, is written into `run.plugins` in the resolved config as run metadata. `run.plugins` is output only: setting it as an override fails with a message pointing to `--plugins`.

### 3.2 Config search path

The CLI collects config directories from the plugins loaded in §3.1 and passes them to Hydra as `hydra.searchpath` overrides, ahead of `pkg://hollow_knight_rl_plus.conf`. A plugin can therefore add new `algo/`, `trick/`, `env/` options, or shadow a built-in preset by using the same name. An experiment file and the files beside it are loaded too (§4), so a user's own bases need no plugin.

### 3.3 Short-name scoping

The registry is keyed by `(group, name)`, so `spec/Categorical` and `action_distribution/Categorical` can coexist. A group is the slot's interface name from the catalogue (00 §3) in snake case.

- Every slot path in the extension-point catalogue (00 §3) declares its registry group (e.g. `algo.programs.*.stages.<stage>.*` → `step`, `model.dist` → `action_distribution`, `env.reward.terms.*` → `reward_term`). A short name is looked up in the group of the slot where it appears.
- In a nested argument that is not a slot (e.g. a `ScalarSchedule` inside a selector), the name is looked up across all groups and must be unique.
- `_target_: group/Name` is always accepted and never ambiguous.
- An ambiguous or unknown name fails at build time and lists the candidates with their groups.

## 4. Command line

`hkrl [--plugins a,b] <command> ...`. **Every experiment is a file** (decided 2026-11-18): `hkrl train --config experiments/hornet_drq.yaml --name hornet_drq`. There are no command-line overrides, so every run has a file in the repo that can be diffed, reviewed and run again.

```yaml
# experiments/hornet_drq.yaml
defaults:
  - hk_hornet                 # another file beside this one, or a packaged bundle: /experiment/hk_hornet
  - /trick: [drq]             # tricks; `- override /algo: ppo` picks another preset
algo:                         # then what it changes
  programs: {main: {stages: {optimize: {optimizer: {lr: 3.0e-4}}}}}
```

- **Composition.** The file is a Hydra config applied at the top level over `run.yaml` (no `@package` header needed): its defaults list names its bases, then its own values win. Every `.yaml` beside it is loaded with it (as the config group `experiments`), so a file can name a sibling by its name as a base; bases can chain. The config tree is the one of §3.2: `pkg://hollow_knight_rl_plus.conf` plus plugin search paths. A hook is removed with `hooks.<name>: null`.
- **Run directory.** `outputs/<name>/`. A name that exists is refused (`hkrl resume <name>` continues a run); the log goes to `<run dir>/hkrl.log`.
- **No Hydra app.** The CLI composes with Hydra's compose API (`cli.compose_file(path)`); Hydra's own run directories and `--multirun` sweeps are not used (a sweep is one file per value). Notebooks and tests call `cli.compose(overrides)` or `cli.compose_file(path)` and then `cli.train(cfg, out)` and so on; without `out` there is no run directory.

| Command | Purpose |
|---|---|
| `hkrl train --config <file> --name <name>` | Build and run a schedule into `outputs/<name>`; freezes the composed config as `<run dir>/config.yaml` and checkpoints the run (07 §4) |
| `hkrl resume <name>` | Continue a run from its newest checkpoint with its frozen config (07 §4) |
| `hkrl eval <name> [checkpoint]` | Evaluation phases only, from a checkpoint, without learning |
| `hkrl record --config <file> --name <name>` | Demo recorder (03 §6), episodes into `outputs/<name>/episodes` |
| `hkrl check --config <file>` | Compose and validate a config without running anything: key graph, specs, privilege, capabilities, resolved stage order. The fastest way to test a new trick |
| `hkrl list` | List registered components by group (with the keys each provides), and the presets and tricks of every config group |

`resume` and `eval` take a run's name. The M0 feasibility probes stay scripts (`scripts/`, needed only when setting up a machine or a game version); a `dataset` command is deferred until there is a need (datasets load through config today).

All commands also work as library calls (see above).

## 5. Tricks as patches

Hydra's `@package _global_` merges work for tricks that touch fixed paths, but they cannot say "every program" or "only if the slot exists". Tricks therefore use an explicit patch format that the builder applies after Hydra composition and before instantiation:

```yaml
# @package trick.drq
# conf/trick/drq.yaml
patches:
  - at: "algo.programs.*.stages.prepare"    # glob over config paths
    merge: {augment: {_target_: RandomShift, pad: 4, keys: [obs/pixels], _order_: 100}}
    when: {source_has_key: obs/pixels, program_supports: obs_augmentation}
                                           # per matched program: skips latent imagination programs and standard PPO
conflicts: [svea]                           # optional; build fails if both are enabled
```

Each trick file starts with `# @package trick.<name>`, using its own file name. Hydra merges every config selected from one group into the same node, and OmegaConf replaces lists on merge, so without the header a second trick's `patches` would silently replace the first's. `hkrl check` fails on a trick file whose package does not match its file name.

| Field | Meaning |
|---|---|
| `at` | Config path; `*` matches one level, `**` any depth |
| `set` / `merge` / `delete` | Replace, deep-merge, or remove at the matched paths |
| `when` | Conditions: `source_has_key` (key present in the spec of the data source of the program containing the matched path; for matches outside a program, false), `env_has_key` (key present in the env's record spec), `program_supports` (the matched program declares a capability in `supports`, 05 §7.1), `slot_present` (a full config path, for conditions outside programs), `tag`, `trick_enabled`. Each condition is evaluated per matched path, so one glob can apply to some programs and skip others |
| `requires` / `conflicts` | Other tricks or plugins that must / must not be enabled |
| `fn` | Optional `my_pkg.tricks:apply`: a Python function that edits the config, for patches no declarative form can express. It receives the config, the env record spec and the source spec of every program |

- Verified on Hydra 1.3.8: with the header, `+trick=[a,b]` yields `trick.a` and `trick.b` in selection order; a file without it shows up as a stray `trick.patches` key, which is how `hkrl check` detects it.
- Tricks are enabled in an experiment file's defaults list, `- /trick: [drq, spr]` (`+trick=[drq,spr]` in `compose`); the builder applies them in the order of the keys under `trick` (the selection order) and records every applied patch in the run metadata and in `hkrl check` output.
- Patches are applied in two passes so that key conditions can be answered without constructing anything (07 §2). Pass 1 applies patches under the schema-defining paths `env.*`, `algo.programs.*.source` and the selectors (`actor.selector`, `schedule.phases.*.collect.selector`, whose `behavior/*` keys are part of the record spec), with config conditions only (`source_has_key` or `env_has_key` there is a build error). A pure schema pass then describes the env record spec and each source's spec from config (`describe`, 07 §2). Pass 2 applies all other patches with every condition available; pass-2 patches may not change schema-defining paths, so conditions never need re-evaluation.
- `run.*` cannot be patched: seeds and tags are read before any patch applies.
- **A trick depends only on contracts** (decided 2026-11-18): stage names, key names and specs, and the `supports` tags programs declare. Never on names a preset author chose (a program called `main`, a step called `q`, `target` or `frames`): those differ between presets and change over time, and a trick keyed on them breaks silently. A wildcard matches only paths that exist, so a path is itself a condition (`algo.programs.*.stages.after.target` finds only programs with that slot), and a trick that must run after a stage's other modifiers of a key uses a higher `_order_` than theirs (default 0) instead of naming them. A change that needs a preset's own step names is a part swap in that preset (e.g. soft target updates: `after.target: {_target_: TargetUpdate, every: 1, tau: 0.005}`), not a trick. The same rule holds for shared configs: a shared schedule counts `{updates: N}` (all programs), not `updates.main`; an experiment that patches a program by name pins its algorithm in its defaults.
- **A trick that changes nothing is an error**: after both passes, an enabled trick none of whose patches applied fails the build (a typo, or no program it suits). Each patch that matched nothing is logged as a warning (it may be intended: one trick can cover several kinds of program). A consequence: a trick gated only by `tag` or `env_has_key` fails whenever its condition is false, so it cannot be left enabled in a shared experiment for runs it does not suit; enable it per run instead.
- **Program copies are written out first.** A value under `algo.programs` that only references another part of it (`stages: ${algo.programs.main.stages}`) is replaced by a copy before pass 1, so tricks see the copied program's steps.
- A trick may still be plain Hydra YAML when it only needs fixed paths; both forms compose.

## 6. Ordering inside a stage

Integer `_order_` values (05 §2) do not compose: two independent tricks cannot know each other's numbers. Order within a stage is therefore resolved as:

1. **Roles per key.** For each key, a step is a *creator* (provides it without requiring it), a *modifier* (requires and provides it, i.e. rewrites it in place, like `ToFloat` or `RandomShift` on `obs/pixels`), or a *reader* (requires it only). A key that exists in the source counts as created by the source.
2. **Data dependencies**: creators of a key run before its modifiers, and modifiers before its readers. Modifiers are never ordered relative to each other by data dependencies, so in-place chains cannot form cycles.
3. **Explicit constraints**: `_after_: [names]` and `_before_: [names]` on a stage entry. Two modifiers of the same key must be ordered by these (or by `_order_`); if neither is given, the build fails with an "ambiguous order of modifiers of `<key>`" error naming both, rather than falling back silently.
4. **`_order_`**: optional integer tie-breaker; then name, but only between steps with no shared keys. Preset steps keep the default 0, so a reusable part that must run after them uses a higher value (DrQ's augmentation: 100) instead of `_after_` with their names, which a trick must not depend on (§5). Two such parts with the same value still fail as ambiguous.

Per-writer leaves are not shared keys: steps that each write their own leaf under a namespace meant for it (e.g. `mask/loss/<step>`, `metric/<step>/…`, `loss/<name>`) are neither creators nor modifiers of each other's leaves, so they need no mutual order.

A trick that wants to keep the original representation writes a new key instead (e.g. `obs/pixels_aug`) and re-points downstream steps (01 §1.1), which avoids modifier ordering altogether. Cycles and unsatisfiable constraints fail at build time; `hkrl check` prints the resolved order. The same rule applies to every named collection (stages, `model.modules`, signal sources, reward terms, obs transforms, hooks).

## 7. Testing kit for plugins

`hollow_knight_rl_plus.testing` is public and versioned with the framework:

- `check_step(step, spec)`: runs a step on a mock batch generated from a spec and verifies it reads only its declared `requires` and writes exactly its `provides`, with matching specs and privilege.
- `check_signal_source`, `check_codec` (decode/encode round trip, mask shapes), `check_input_sink` (release-all on every exit path), `check_selector`, `check_data_source`.
- `preset_matrix(presets, tricks)`: builds and runs N updates on `MockEnv` for every compatible combination; skips combinations whose `when` conditions exclude them, and reports them.
- `MockEnv` and `MockModConnection` fixtures.

The framework's own tests use the same kit, so a third-party component is held to exactly the same contract as a built-in one.
