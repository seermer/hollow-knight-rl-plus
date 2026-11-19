# Overnight work, 2026-11-18: frame source decision and whole-codebase review

The plan is [overnight-plan-2026-11-18.md](overnight-plan-2026-11-18.md). Everything is on the local branch
`dev/capture-profile`; nothing was pushed or merged.

## 1. Frame source

The full comparison is in [2026-11-18-frame-source.md](2026-11-18-frame-source.md). **`mod_sync` is now the `env=hk`
default.** It was the only option fast at every observation size: 125 vs 53 decisions/s at 160×90, 79 vs 52 at
1280×720. Its realtime frames are 1–4 ms old (WGC 12–24 ms). Screen capture stays as `env/frames=wgc`.

Found and fixed while checking it live:

- The mod's image was **upside down** (flip now off by default). Timings were unaffected.
- **PyTorch's idle threads burned ~6 CPU cores** at observation sizes of 320×180 and up, in every option, so
  `OMP_WAIT_POLICY=PASSIVE` is now the package default. Python CPU went from 6.0 to 0.15 cores at the same speed.
- Minimised windows now keep playing with exact frames (WGC stopped).

## 2. Independent review

An Opus reviewer at medium effort read the whole repository. It was told only the goal (RL for Hollow Knight from
pixels) and the priority (flexibility and customizability). I checked every finding in the code. Results:

| # | Finding | Verdict | What was done |
|---|---|---|---|
| 1 | No checkpoint or resume; a failed reset ends the run and the learning is lost | Real | **Stopgap applied:** `hkrl train` saves `learner.pt` (model, targets, optimizers, step states, counters) at the end, also when the run fails. Full checkpoint/resume and `hkrl eval` **recorded** (large) |
| 2 | A half-finished `HKEnv.open()` (e.g. no window found) left a state the reset retry could not leave; an `AssertionError` crashed the run | Real bug | **Fixed:** `open()` is all or nothing; the reset retry reopens. A reconnect keeps a running game instead of killing and relaunching it. Test added |
| 3 | An observation pipeline with more than one output got zeros for every output but `pixels`, silently | Real bug | **Fixed:** every leaf of the pipeline's spec is written; a mismatch raises. Test added |
| 4 | A soft-paused game in step-locked mode (park before learning, `max_block_s`) rendered uncapped (1000+ fps), competing with the learner for the GPU | Real | **Fixed** in the mod: a soft pause renders at the realtime rate (60 fps) |
| 5 | Signals are fixed in `HKEnv`; the spec's plug-in signal sources do not exist; the codec's `mask()` is never called | Real gap | **Recorded** (redesign) |
| 6 | Mod frames are shrunk before a crop, so the crop upscales | Real bug | **Fixed:** with a crop the mod sends full frames. Test added |
| 7 | Beta-distribution sampling reseeded the CUDA random generator of every device | Real bug | **Fixed:** the CUDA generators are restored too |
| 8 | Trick conditions always check the program `main`; programs written as interpolations are not matched | Real | **Recorded** (needs a design for program-relative conditions) |
| 9 | Learning every k steps is allowed on an env whose clock keeps running | Design | **Recorded** (a capability check; trade-off: some users may want it) |
| 10 | The actor's steps come from the first program in the config | Design | **Recorded** |
| 11 | Replies to fire-and-forget messages (input release, timed-out requests) piled up forever | Real | **Fixed:** they are dropped on arrival, and unclaimed replies are bounded. Test added |
| 12 | Hooks cannot be configured; `hkrl eval/probe/dataset` are missing | Real gap | **Recorded** |
| 13 | Components inside `env` were looked up in every registry group | Real | **Fixed:** codec, obs, reward and termination slots map to their groups |
| 14 | The rollout tail is cloned on every update | Checked | **No change:** one 160×90 frame per update, negligible |
| 15a | `RandomShift` used the global random generator | Real | **Fixed:** uses the run's generator |
| 15b | `stale_policy` typos meant "invalidate" | Real | **Fixed:** validated (and `mod_frames.readback`) |
| 15c | The mod's version check compared only the major (0), so 0.2 and 0.3 matched | Real bug | **Fixed:** major.minor must match while the major is 0 |
| 15d | `FrameShare` leaked a texture when the screen size changed | Real | **Fixed** |
| 15e | `Collector.close()` never closed its sinks | Real | **Fixed** |
| 16 | No tests of the mod-frame path in `HKEnv` | Real gap | **Fixed:** the fake game now offers `frame_share` through a real shared-memory ring. Step-locked (sync, async), realtime, crop, missing-`frame_share` tests. The `+experiment=hk_hornet` fake-game test now runs the new default |

Also fixed while working:

- The mod-frame reader could skip the newest frame when two arrived close together.
- Mod frames and BGRA frames are converted with OpenCV instead of numpy indexing (~3× cheaper at full size).

Checks: ruff check, ruff format (120) and lint-imports pass. The full test suite passes (316 passed, 2 skipped).
Live: 4 episodes with resets (`m2_hk_env_check.py`) and the minimise check, both clean.

## 3. Decided with you, then done (branch `dev/review-decisions`)

The items recorded overnight were discussed one by one. Two standing rules came out of it: prefer the simplest
design over guards for rare cases, and reusable parts (tricks, swaps, shared configs) depend only on framework
contracts (stage names, keys, interfaces, declared `supports` tags), never on names a preset author chose.

| # | Item | Decision | Done |
|---|---|---|---|
| 4 | Learning while the game keeps running | Allowed, no check: realtime training is a real use case | One line in 08 §4.4 and the `HKEnv` docstring (use the `AsyncDriver` for long updates) |
| 5 | Which program the actor's steps come from | All programs | The acting steps of every program; one written in two programs runs once; two different steps on one key fail the build |
| 1 | Checkpoint, resume, eval | Every N learner updates, at the end and on failure; keep 3; replay only in the newest; frozen config, no compatibility checks | `hooks.checkpoint` (`{updates: 1000}`), `<run dir>/config.yaml`, `hkrl resume`, `hkrl eval`; the `learner.pt` stopgap is gone |
| 2 | Signals and masks | Signals stay hard-coded (a new one needs the mod anyway); every consumer picks its own keys. Masks off by default everywhere; masked behaviour comes from separate parts | The codec gets exactly its `requires_signals` and its `mask()` is recorded (`mask_spec`); `MaskedGreedy`, `MaskedEpsilonGreedy`, `MaskedUniform`, `MaskedSample`, `MaskedCategoricalPolicy`; `CategoricalTarget(next_action: Argmax \| MaskedArgmax)`. No signals into the obs pipeline, no per-signal privilege list |
| 3 | Trick conditions | A trick that changes nothing is an error, each unmatched patch a warning; tricks depend only on contracts | `polyak` removed (it edited a named step: now a part swap); `cql` checks the `q_learning` tag; `drq` orders by `_order_`; program copies written out before tricks; shared schedules count `{updates: N}`; experiments that patch `main` pin `algo=rainbow` |
| 6 | Hooks and commands | Hooks from config; `eval` and `list`; `probe` stays scripts; `dataset` deferred | `hooks.<name>` in `run.yaml` (`log`, `tensorboard`, `checkpoint`); `hkrl list` shows presets and tricks |
| — | Parts instead of flags | Flags that pick between designs become parts; `HKEnv` first | `env.frames: ModFrames \| WgcFrames` replaces `frame_source`/`mod_frames`/`frame_marker`. The clock stays a mode value: a clock is a mode of the mod's protocol (like signals), and a Python part for it would have to reach into `HKEnv` internals |
| 7 | Resets while minimised | Check live, then the one-line change | See below |
| 8 | Pixel signals on mod frames | Dropped: nothing reads signals from pixels | — |
| 9 | Clean CPU numbers | Dropped: the decision does not change | The spoiled CPU lines were removed from the notes |

**Resets while minimised** (`scripts/m2_minimise_check.py`, live): with `ModFrames` a reset no longer restores a
minimised window (`WgcFrames` still does: it gets no frames while minimised). Three full episodes with the window
minimised, each ended by the hero's death: 0 reset failures, 0 faults, the window still minimised after every reset
(resets 1.1 s, and 8.6 s after a death, the usual scene reload). Before and after: 150 steps each behind other
windows, minimised and restored, every step the exact stepped frame, 0 faults, 134-139 decisions/s, focus never
taken.

Checks: ruff check, ruff format (120) and lint-imports pass; the full test suite passes (325 passed, 2 skipped).
