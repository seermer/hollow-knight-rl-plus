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
uv sync                          # add --extra hk --extra tb for Hollow Knight and the live dashboard
```

## Commands

```bash
uv run hkrl list                                   # registered components by group, presets and tricks
uv run hkrl check                                  # compose, patch and validate; prints the resolved pipeline
uv run hkrl train                                  # Rainbow on the mock env (minutes)
uv run hkrl train +trick=[drq]                     # with a trick
uv run hkrl train +experiment=atari_sanity env.game=Freeway   # data-efficient Rainbow, Atari 100k
uv run hkrl train +experiment=hk_hornet +acceptance=hk_m2       # Hollow Knight: Hornet, with M2 acceptance checks
uv run hkrl train algo=ppo schedule=tiny_onpolicy  # PPO on the mock env
uv run hkrl train +experiment=atari_ppo env.game=Pong            # PPO, CleanRL reference setting
uv run hkrl train +experiment=atari_der env.game=KungFuMaster    # data-efficient Rainbow, published DER setting
uv run hkrl train algo=bc schedule=offline dataset.roots=[outputs/<run>]   # behaviour cloning from episode files
uv run hkrl record +experiment=hk_hornet           # record your own play as demonstrations (game window comes to front)
uv run hkrl train env=mock_hybrid algo=ppo_hybrid schedule=tiny_onpolicy   # hybrid actions: a type and a duration
uv run hkrl train algo=dreamer env.size=36 "model.modules.wm_decoder.shape=[1,36,36]"   # world model, learning in imagination
uv run hkrl train driver._target_=AsyncDriver "~hooks.checkpoint"   # learner in its own process (no checkpoints)
uv run hkrl resume outputs/<date>/<time>           # continue a stopped run from its newest checkpoint
uv run hkrl eval outputs/<date>/<time>             # play the evaluation phases with its newest checkpoint
```

Any config value can be overridden on the command line (Hydra syntax). Runs write `config.yaml` (the frozen
config `resume` and `eval` read; edit it by hand only for a deliberate fix), `checkpoints/` (every 1000 learner
updates, at the end and when the run stops on an error or Ctrl+C; the newest 3, the newest with the replay),
`metrics.csv`, `resolved.yaml` and `result.json` to their output directory (`outputs/<date>/<time>/`). Event
hooks (logging, dashboard, checkpoints, your own) are config: `+hooks.<name>={_target_: ...}`, `~hooks.<name>`.

## Watching a run

- **Live dashboard:** `uv run tensorboard --logdir outputs`, then open http://localhost:6006. Charts update about
  every 10 s, with environment steps on the x-axis: `episode/train/*` and `episode/eval/*` have one point per
  episode (return, length, `win`, `boss_hp_frac`, reward per term, `end/<reason>`); `env/*` is the game's
  health once a minute (decisions per second per clock, resets, faults, game restarts); `main/*` is learning
  (loss, gradient norm).
- **Terminal:** a progress line every 30 s. **Files:** `metrics.csv` (every value), `episodes/epNNNNNNNN/`
  (per episode: `obs-pixels.mkv`, what the agent saw as a lossless video any player opens; `records/`, what it did and got; `meta.json`), `result.json` at the end with the acceptance table.
- **Stopping:** Ctrl+C in the run's terminal saves a checkpoint, closes the game and restores its settings;
  `hkrl resume <run dir>` continues later.

While a Hollow Knight run trains, use the PC normally. The game window opens in front when it starts; move it back
with Alt+Tab. After that it sits behind other windows and keyboard
or mouse input never reaches it. Watching it in focus is fine; training then runs at about normal game speed
(the display caps it) instead of about 3x. Minimising it is fine, for the whole run: the helper mod hands frames to
Python directly, so play and resets go on and the window stays minimised. With screen capture
(`env/frames=wgc`) minimising stops capture, drops the current episode as invalid, and the next
reset restores the window. Keep the PC from sleeping.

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
