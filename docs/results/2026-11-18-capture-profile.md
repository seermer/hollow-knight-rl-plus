# What screen capture costs HKEnv (2026-11-18)

> Superseded by [the measured comparison](2026-11-18-frame-source.md): its mod-side estimate (~120 decisions/s)
> is now measured (125 at 160×90), and mod frames are the `env=hk` default.

Question (00 §7): would observations from the helper mod, instead of WGC screen capture, make the env faster? The
note asked to profile a step-locked episode first.

Answer: **yes, by about 2× for the env alone.** Capture is the largest part of a step-locked step, larger than the
game itself. It barely costs CPU, memory or game speed. The cost is the wait: a frame reaches Python
about 8.5 ms after the game presented it, and the full-size frame then takes 3 ms to shrink. Whether training gets
faster depends on what else limits it (below).

Setup: `scripts/profile_capture.py` (`uv run --extra hk --with psutil python scripts/profile_capture.py`), random
actions vs Hornet, game window behind other windows (the training setup), 1280×720 game, 160×90 gray observations,
display at 160 Hz, RTX 5080, 16 logical CPUs. Two step-locked episodes (1,630 steps), one realtime episode (665
steps), then the game stepped alone with capture open and closed (300 steps each). No faults, no marker misses
while playing. Raw numbers: `outputs/profile/capture-20261118-093414.json`. A first run of the
same phases (`capture-20261118-093100.json`, 1,785 steps) agreed within 1 ms.

## Step-locked step (the training clock)

| Part | Mean ms | Share | Replaced by mod-side frames? |
|---|---|---|---|
| Game simulates and renders 4 frames | 6.0 | 32% | no |
| **Waiting for the captured frame** | **8.8** | **47%** | yes |
| Observation pipeline (gray + resize of the 1280×720 frame) | 2.9 | 16% | mostly (0.04 ms at 160×90) |
| Frame marker, signals, input | 0.2 | 1% | marker goes away |
| Rest (codec, record, reward) | 0.7 | 4% | no |
| **Total** | **18.7** | | |

- 53.5 decisions/s while stepping; 40/s counting resets (5 s each on average: one mid-fight, others after deaths).
- The wait is the compositor's: a frame is presented, Windows composes the desktop at the display's refresh
  (6.25 ms at 160 Hz), and only then WGC hands it over. Presented → in Python: 8.5 ms (p95 9.2), about 1.4
  refreshes. This is a floor for WGC, not something to tune. On a 60 Hz display it would be larger.
- WGC delivers only about 1 frame per step: the game renders its 4 frames faster than one refresh, so the
  intermediate frames are never composed. Nothing is lost (the env uses only the last one).

Estimate with frames from the mod: 6.0 (game) + about 1 (GPU downscale and readback of a 160×90 image, not yet
measured) + 0.8 ≈ **8 ms, about 120 decisions/s**, 2.3× now. The readback is the unknown: Unity's
`AsyncGPUReadback` normally finishes a frame or more later, and in step-locked mode the game is held right after the
step's last frame. So the mod may need a synchronous readback of the small image, or one more frame. A prototype
would settle it.

## Realtime (the evaluation clock)

15.0 decisions/s, as configured, so speed does not change. What changes is how old the observation is when the
agent gets it:

| | Mean ms | p50 | p95 |
|---|---|---|---|
| Frame age when it reaches Python (from the end of its game frame) | 15.4 | 19.3 | 29.4 |
| Frame age when `step()` returns it | 19.8 | 23.6 | 33.9 |

With mod-side frames the compositor wait goes away and the 3 ms resize shrinks to almost nothing, leaving roughly the
readback time. That is about 15–20 ms less, a quarter of a decision (67 ms). Small, as the open question expected.

## Resources

| | Step-locked | Realtime | Game idle (realtime, nothing read) |
|---|---|---|---|
| CPU, this process (cores) | 0.44 | 0.23 | 0.07 |
| of which the capture thread (busiest other thread) | 0.04 | 0.14 | 0.05 |
| CPU, game (cores) | 0.87 | 0.39 | 0.28 |
| CPU, `dwm.exe` (cores) | 0.02 | 0.03 | 0.01 |
| Memory (RSS), this process / game | 735 / 683 MiB | 747 / 690 MiB | 724 / 603 MiB |
| GPU utilisation (whole GPU) | 14% | 24% | 3% |
| Copied out of capture | 188 MiB/s (3.6 MB per frame) | 204 MiB/s | |

- One observation is 14 KB; one captured frame is 3.6 MB, 256× more. Copying it takes 0.4 ms on the capture thread,
  so on this machine the traffic is not a cost worth chasing.
- Memory: capture holds a few frame buffers (python RSS 25 MiB lower with capture closed). Nothing grows.

## Capture open vs closed (game stepped alone, as fast as it goes)

| | Capture open | Capture closed |
|---|---|---|
| Time per 4-frame step | 5.60 ms | 5.60 ms |
| Game frames/s | 715 | 714 |
| Game CPU (cores) | 3.65 | 2.83 |
| GPU utilisation | 26% | 16% |

An open capture session does not slow the game. It costs some GPU and game CPU, most likely the copies WGC makes
for each frame. Each section ran for only 1.7 s, so treat the CPU and GPU figures as rough.

## What it means

- **Env alone:** mod-side frames would take a step from 18.7 ms to about 8 ms. That is the speed gain the open
  question could not tell.
- **Training:** M2 trained at 12–15 steps/s with one update per step under `SyncDriver`, so learning, not the env,
  set the pace. A faster env alone does not change that. It matters with `AsyncDriver` (M4), with fewer updates
  per step, or with several envs, where the env's 53/s becomes the limit.
- **Reliability** stays the main argument (exact frame identity, works when minimised, no marker, no catch-up
  frames at resets: 5 sync frames and 2 skipped misses in this run's 4 resets).
- **Cost** is unchanged from the open question: GPU readback under Unity 6 and BepInEx, a shared-memory protocol,
  and redoing the M0 pixel checks against the mod's image.

## Not measured

- The mod-side path itself (readback time and its effect on the game's frame time).
- A 60 Hz display; the game window in front (M2: display-capped at about 15 decisions/s).
- More than one realtime episode.
