# hollow-knight-rl-plus

A plug-and-play reinforcement learning framework for Hollow Knight boss fights from pixels. Methods are
assembled from small keyed components, so a trick is one component plus a config patch, usable by every
method that provides the keys it needs. Rainbow and PPO are the baselines, with hybrid actions (a type and a
duration) and a world-model preset that learns in imagination; Atari and mock envs validate them.

The design lives in [docs/spec](docs/spec/00-overview.md); this file is the quickstart.

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. CUDA wheels come from PyTorch's index (see
`pyproject.toml`).

```bash
uv sync                          # add --extra tb for the live dashboard
```

## Commands

```bash
uv run hkrl list                                   # registered components by group, presets and tricks
uv run hkrl check --config experiments/mock_rainbow.yaml                      # compose, patch and validate
uv run hkrl train --config experiments/mock_rainbow.yaml --name mock_rainbow  # Rainbow on the mock env (minutes)
uv run hkrl resume mock_rainbow                    # continue a stopped run from its newest checkpoint
uv run hkrl eval mock_rainbow                      # play the evaluation phases with its newest checkpoint
uv run hkrl record --config experiments/hk_hornet.yaml --name hornet_demos    # record your own play (game window comes to front)
```

Every experiment is a file in `experiments/`, run with `--config <file> --name <name>`; there are no
command-line overrides. A file names its bases, then sets what it changes:

```yaml
# experiments/hornet_drq.yaml
defaults:
  - hk_hornet                 # another file in experiments/, or a packaged bundle: /experiment/hk_hornet
  - /trick: [drq]             # tricks; `- override /algo: ppo` picks another preset
algo:
  programs: {main: {stages: {optimize: {optimizer: {lr: 3.0e-4}}}}}
```

The examples in `experiments/`: the mock env with Rainbow, a trick, PPO, hybrid actions, a world model and the
async learner; Atari (`atari_sanity_freeway`, `atari_der_kungfumaster`, `atari_ppo_pong`); Hollow Knight
(`hk_hornet`, `hk_hornet_m2` with the M2 acceptance checks, `bc_hornet_demos` cloning your recorded play).

A run goes to `outputs/<name>/` (a name that exists is refused) and writes `config.yaml` (the frozen config
`resume` and `eval` read; edit it by hand only for a deliberate fix), `checkpoints/` (every 1000 learner updates,
at the end and when the run stops on an error or Ctrl+C; the newest 3, the newest with the replay), `metrics.csv`,
`hkrl.log`, `resolved.yaml` and `result.json`. Event hooks (logging, dashboard, checkpoints, your own) are config:
`hooks.<name>: {_target_: ...}`, removed with `hooks.<name>: null`.

## Watching a run

- **Live dashboard:** `uv run tensorboard --logdir outputs`, then open http://localhost:6006. Charts update about
  every 10 s, with environment steps on the x-axis: `episode/train/*` and `episode/eval/*` have one point per
  episode (return, length, `win`, `boss_hp_frac`, reward per term, `end/<reason>`); `env/*` is the game's
  health once a minute (decisions per second per clock, resets, faults, game restarts); `main/*` is learning
  (loss, gradient norm).
- **Terminal:** a progress line every 30 s. **Files:** `metrics.csv` (every value), `episodes/epNNNNNNNN/`
  (per episode: `obs-pixels.mkv`, what the agent saw as a lossless video any player opens; `records/`, what it did and got; `meta.json`), `result.json` at the end with the acceptance table.
- **Stopping:** Ctrl+C in the run's terminal saves a checkpoint, closes the game and restores its settings;
  `hkrl resume <name>` continues later.

While a Hollow Knight run trains, use the PC normally. The game window opens in front when it starts; move it back
with Alt+Tab. After that it sits behind other windows and keyboard
or mouse input never reaches it. Watching it in focus is fine; training then runs at about normal game speed
(the display caps it) instead of about 3x. Minimising it is fine, for the whole run: the helper mod hands frames to
Python directly, so play and resets go on and the window stays minimised. Keep the PC from sleeping.

What the agent sees is set in `env.obs` and prepared by the mod on the GPU, in this order: crop to a box
(`crop: [x, y, w, h]` in screen pixels), resize (`size: [height, width]`), gray or RGB (`color`), then pad
(`pad: [height, width]`, `pad_value`). Change them in an experiment file; the mod needs no rebuild.

## How a run is put together

| Config group | What it chooses |
|---|---|
| `env` | `mock`, `mock_hybrid`, `atari`, `hk` (Hollow Knight; the fight comes from `scenario`) |
| `algo` | method presets: model, buffer, actor, programs of steps (`rainbow`, `rainbow_rnn`, `ppo`, `ppo_hybrid`, `bc`, `dreamer`) |
| `schedule` | phases: warm-up, training with a replay ratio, evaluation (`smoke`, `tiny`, `atari100k`) |
| `trick` | patches over presets (`drq`, `cql`), enabled with `+trick=[a,b]` |
| `experiment` | bundles of the above (`atari_sanity`) |
| `driver` | `SyncDriver` (default: collect and learn in turn) or `AsyncDriver` (learner process) |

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
    merge: {augment: {_target_: RandomShift, pad: 4, keys: [obs/pixels], _order_: 100}}
    when: {source_has_key: obs/pixels, program_supports: obs_augmentation}
```

  A trick may depend only on stages, keys and the `supports` tags programs declare, never on a preset's own
  program or step names. A trick that changes nothing fails the build; a patch that matches nothing is a warning.
- **Masks** are applied only by parts named for it (`MaskedGreedy`, `MaskedSample`, `MaskedArgmax`, …); a codec
  with a `mask_spec` writes `mask/action`, and every other part ignores it.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run lint-imports && uv run pyright src
git config core.hooksPath .githooks                # enables the merge gate on commits to main
```
