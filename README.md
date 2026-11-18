# hollow-knight-rl-plus

A plug-and-play reinforcement learning framework for Hollow Knight boss fights from pixels. Methods are
assembled from small keyed components, so a trick is one component plus a config patch, usable by every
method that provides the keys it needs. Rainbow is the first baseline; Atari and a mock env validate it.

The design lives in [docs/spec](docs/spec/00-overview.md); this file is the quickstart.

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. CUDA wheels come from PyTorch's index (see
`pyproject.toml`).

```bash
uv sync
```

## Commands

```bash
uv run hkrl list                                   # registered components by group
uv run hkrl check                                  # compose, patch and validate; prints the resolved pipeline
uv run hkrl train                                  # Rainbow on the mock env (minutes)
uv run hkrl train +trick=[drq]                     # with a trick
uv run hkrl train +experiment=atari_sanity env.game=Freeway   # data-efficient Rainbow, Atari 100k
```

Any config value can be overridden on the command line (Hydra syntax). Runs write `metrics.csv`,
`resolved.yaml` and `result.json` to their output directory.

## How a run is put together

| Config group | What it chooses |
|---|---|
| `env` | `mock`, `atari` |
| `algo` | method presets: model, buffer, actor, programs of steps (`rainbow`) |
| `schedule` | phases: warm-up, training with a replay ratio, evaluation (`smoke`, `tiny`, `atari100k`) |
| `trick` | patches over presets (`drq`, `polyak`), enabled with `+trick=[a,b]` |
| `experiment` | bundles of the above (`atari_sanity`) |

A program is a list of stages (`prepare`, `forward`, `targets`, `losses`, `optimize`, `after`), each a
dict of named steps. The builder orders steps by the keys they read and write, checks that every key a
step needs is provided with a compatible spec, sizes the sampled windows from what the steps read, and
keeps privileged keys (e.g. the reward) off the acting path. A miswired config fails in `hkrl check` with
the config path and the missing key.

## Extending

- **Any importable class** can be used directly: `_target_: my_pkg.MyLoss`.
- **Short names** come from the registry. A plugin module's `register(ctx)` adds components and config
  directories; load it with `hkrl --plugins my_module ...`, `HKRL_PLUGINS=my_module`, or an entry point in
  the group `hollow_knight_rl_plus.plugins`. A plugin can replace a built-in by registering the same name.
- **A trick** is a YAML file in `conf/trick/` starting with `# @package trick.<name>`, holding patches:

```yaml
# @package trick.drq
patches:
  - at: "algo.programs.*.stages.prepare"
    merge: {augment: {_target_: RandomShift, pad: 4, keys: [obs/pixels], _after_: [frames]}}
    when: {source_has_key: obs/pixels, program_supports: obs_augmentation}
```

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run lint-imports && uv run pyright src
git config core.hooksPath .githooks                # enables the merge gate on commits to main
```
