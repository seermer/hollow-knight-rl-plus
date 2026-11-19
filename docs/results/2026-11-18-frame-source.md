# Screen capture vs frames from the mod (2026-11-18)

Question (00 §7): should observations come from the helper mod instead of WGC screen capture? An earlier note
([capture profile](2026-11-18-capture-profile.md)) measured only screen capture and estimated the mod side. This
note measures all four options, side by side, at four observation sizes.

**Decision: `mod_sync` is the `env=hk` default** (`env.frames: {_target_: ModFrames, readback: sync}`).
Screen capture stays available as `env/frames=wgc`.

## Setup

- `scripts/profile_capture_matrix.py` runs `scripts/profile_capture.py` once per (observation size, option) and
  writes the tables below (`outputs/profile/capture-matrix.md`; raw runs `outputs/profile/capture-*-obs-*.json`).
- Game window 1280×720 behind other windows, as in training. Grayscale observations of 160×90 (the `env=hk` size),
  320×180, 640×360 and 1280×720. Random actions vs Hornet. One step-locked episode and one realtime episode per
  run. Display at 160 Hz, RTX 5080, 16 logical CPUs.
- Every number is timed in Python around `env.step`, as training sees it. Frame age is measured from the end of the
  game frame the observation shows (mod messages carry a QPC time, the clock of `perf_counter`).
- The four options:
  - `wgc`: Windows.Graphics.Capture; the full 1280×720 frame goes to Python, which shrinks it (the M0 choice).
  - `mod_sync`: at the end of the frame the mod copies the finished image (HUD included) on the GPU and shrinks it
    by repeated halving (a box filter, like an area resize). It reads the small image back at once and writes it
    into shared memory with its frame number.
  - `mod_async`: the same, with an asynchronous readback polled every frame and while the step-locked gate holds
    the game.
  - `mod_full`: the mod reads back the full frame and Python shrinks it, like WGC frames. At 1280×720 nothing is
    shrunk, so there it is the same run as `mod_sync`.

## Results

Decisions per second in step-locked mode (the env alone) / mean frame age at use in realtime mode, ms:

| Observation | `wgc` | `mod_sync` | `mod_async` | `mod_full` |
|---|---|---|---|---|
| 160×90 | 53.4 / 23.3 | **124.6 / 0.9** | 135.0 / 16.5 | 77.1 / 4.5 |
| 320×180 | 52.5 / 19.8 | **116.5 / 1.0** | 122.1 / 16.5 | 71.7 / 5.4 |
| 640×360 | 50.7 / 12.2 | **109.4 / 1.4** | 110.9 / 17.3 | 71.3 / 5.3 |
| 1280×720 | 52.3 / 23.5 | **79.0 / 4.3** | 73.0 / 21.7 | 79.0 / 4.3 |

At 160×90 (`env=hk`), more rows:

| | `wgc` | `mod_sync` | `mod_async` | `mod_full` |
|---|---|---|---|---|
| Step time, mean / p95 ms | 18.7 / 19.4 | 8.0 / 8.6 | 7.4 / 8.3 | 13.0 / 15.9 |
| · game runs its 4 frames, ms | 7.1 | 7.2 | 6.3 | 8.5 |
| · waiting for the frame, ms | 7.6 | 0.0 | 0.0 | 0.4 |
| · observation pipeline, ms | 3.0 | 0.1 | 0.1 | 3.1 |
| Step-locked frame age at use, ms | 11.6 | 0.9 | 1.2 | 4.5 |
| Realtime frame age, p95 ms | 33.8 | 1.0 | 16.8 | 6.1 |
| Bytes per frame to Python | 3.7 MB | 58 KB | 58 KB | 3.7 MB |
| CPU per decision, ms (Python + game + compositor) | 30.6 | 22.2 | 21.3 | 32.1 |
| GPU use, step-locked / realtime, % | 11.6 / 12.5 | 14.1 / 4.5 | 14.5 / 11.1 | 12.3 / 6.8 |
| GPU memory, whole GPU, MiB | 2626 | 2616 | 2876 | 3464 |

The full per-size tables are in `outputs/profile/capture-matrix.md`.

What the numbers say:

- **Screen capture is slow at every size.** About 52 decisions/s, because a frame reaches Python about 8 ms after
  the game presents it (the compositor's delay) and the full frame must then be shrunk. Its realtime frames are
  12–24 ms old.
- **`mod_sync`** is 2.3× faster at the training size and still 1.5× faster at full size. Its frames are 1–4 ms
  old. It moves 64× less data at 160×90.
- **`mod_async`** is 0–8% faster than `mod_sync` at small sizes and slower at full size. In realtime its frames are
  one game frame older (~16 ms), because the readback finishes in the next frame.
- **`mod_full`** pays the Python-side shrink again (3–4 ms a step) and is in between at every size except full
  size, where it is `mod_sync`.

Why `mod_sync`: it is the only option that does well at all four sizes on both speed and freshness, with no large
CPU or GPU cost. `mod_async` gains at most 8% in speed but loses a frame of freshness, and it is the more complex
path.

## Checks after the change (`env=hk` with the new default)

- `scripts/m2_hk_env_check.py --episodes 3 --eval-episodes 1`: 4 resets, no reset failures, no faults, no stale
  steps. The focus was never taken. 92.6 decisions/s with the random-policy loop included. 132 checks that the
  observation is a step's last frame, none failed.
- **The mod's image was upside down** in the benchmark runs: the GPU screen grab is already top-down on D3D11.
  The flip is now off by default (`env.frames.flip_y` turns it on). The timings are unaffected: the flip happened
  in a blit that runs either way. The image now matches the WGC frame (both saved as `outputs/profile/*.obs.webp`).
- **PyTorch's idle threads were burning ~6 CPU cores** in every option at 320×180 and up: pixel tensors over 32k
  elements run on PyTorch's OpenMP threads, which then spin between steps. The package now sets
  `OMP_WAIT_POLICY=PASSIVE` before torch loads, unless you set it yourself. A rerun of `mod_sync` at 320×180 gave
  0.15 cores, at the same speed (124 decisions/s), with frames 0.9 ms old. A 2048² matmul was as fast as before.
- **Minimised window** (`scripts/m2_minimise_check.py`): 150 step-locked steps each behind other windows, minimised
  and restored. Every step got a new frame showing exactly the stepped game frame, with no faults, at 122–126
  decisions/s. Minimised, WGC delivers no frames. Resets while minimised work too (checked later the same
  day: three episodes ending in death), so with mod frames a reset no longer restores the window.

## Notes

- **Crops.** With `env.obs.crop` set, the mod sends the full frame instead (`env.frames.size` is ignored).
  Otherwise Python would crop an already-shrunk image and blow it up again.
- **Readback stalls.** `sync` waits on the GPU for the small copy before the frame is presented. That wait is
  inside "game runs its 4 frames" above (about +1 ms vs `mod_async` at small sizes).
- **Protocol.** 0.3.0 adds the `frame_share` hello option (`mods/HKRLBridge/protocol/PROTOCOL.md`).
