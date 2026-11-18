# M0 feasibility note (2026-11-17)

Exit criterion (00 §6): a written note choosing the default capture, input, reset and clock implementations, based
on the background-input matrix (02 §3.4), the helper-mod checks (08 §7), WGC on a covered window, pixel HUD signals
checked against mod values, and an unattended reset loop.

## Decisions

| Slot | v1 default | Why |
|---|---|---|
| Capture | `WgcFrameSource` (Windows.Graphics.Capture of the game window, client area) | Captures the covered window at the game's frame rate; minimisation is detected |
| Input | `ModSocketSink` (helper mod, `input` role) | Reaches the game unfocused through its own input layer, acknowledges consumption with a frame number, and ignores physical devices while on |
| Reset | `ModReset` (helper mod, `reset` role: load save, then start a Hall of Gods fight directly) | 100 of 100 consecutive resets succeeded, median 1.13 s (below) |
| Clock | `ModClock(step_locked)` for training, `RealtimeClock` (mod `realtime`, capped at 60 fps) for evaluation | Step-locked is exact (fixed game time per frame, fixed frames per step) and agrees with realtime physics |
| Park state | Mod soft pause (game time scale 0 through the game's own `TimeManager`) | Holds the fight state indefinitely and keeps presenting frames |
| Signals | Mod signals (hero HP/soul/position, enemy HP, hit and death events) as the default reward source; pixel mask count as the vanilla health source | Mod values are exact per frame; the pixel count agrees with them (below) |

Not measured: `XInputPadSink` (the ViGEmBus driver is not installed, and the mod route passed, so the driver was
not worth a kernel-driver install). It stays specified but unimplemented.

## Setup

- Hollow Knight 1.5.12620 (Unity 6000.0.61f1), Steam, Windows 11, RTX 5080, display scaled 150%.
- Helper mod `HKRLBridge` 0.1.0, a BepInEx 5.4.23 plugin (the old Modding API does not support this game build),
  loaded from an isolated BepInEx tree so the user's own plugins (an on-screen enemy HP bar and damage numbers)
  never load in RL runs. Saves are redirected to an RL-only folder; slot 1 there is a copy of a save in Godhome.
- Window 1280×720, moved to the bottom of the z-order (covered by other windows) and unfocused throughout.
- Harness: `scripts/m0_hk_feasibility.py` (rerunnable; raw results in `outputs/m0/`).
- Scenario for all fights: Hall of Gods Hornet Protector (`GG_Hornet_1`, attuned).

## Results

### Launch, focus and isolation

| Check | Result |
|---|---|
| Plugins loaded in RL launches | Only `HKRLBridge` (log) |
| Save directory | RL-only folder; the game quits if the redirect fails |
| Focus | The window takes focus when it opens; the mod returns it to the previous window within about a second, and the game is unfocused from then on. Launch is the only moment input could reach the game from the user |
| Launch → mod handshake | about 1 s; save loaded and hero standing about 20 s after launch |

### Background running and capture (02 §3.4)

| Check | Result |
|---|---|
| Game simulates unfocused and covered | 60.0 fps (capped by the mod), no gaps in the per-frame signal stream |
| WGC on the covered window | 53 fps delivered, client area 1280×720 |
| Minimised | Detected (`IsIconic`); capture delivers nothing, the game keeps simulating (120 frames in 2 s); restoring does not take focus |
| Mod → Python signal latency | median 0.12 ms, p99 0.36 ms |
| WGC frame timestamp | about 5 ms *after* the frame reaches Python, so it marks presentation, not capture; arrival time is the usable capture time |

Uncapped, an unfocused game ran at over 1000 fps; the mod's `time` role caps realtime mode at `realtime_fps`.

### Input (mod route)

| Check | Result |
|---|---|
| Reaches the game unfocused | Holding right 0.4 s moves the hero 3.32 units; a jump rises 4.4 units |
| Submit → consumed (mod ack) | 19 ms (at 60 fps: waiting for the next frame start) |
| Consumed → movement in signals | 1–2 frames |
| Physical devices isolated | By construction: with the role on, the hero's actions read only the mod (bindings are not evaluated), and the mod injects nothing into the OS input queue |

### Step-locked clock and capture sync (08 §4.4)

| Check | Result |
|---|---|
| Frames per step | exactly the requested 4 in 40 of 40 steps |
| Game time per frame | exactly 1/60 s |
| Step done → new frame arrives in Python | median 2.6 ms, p90 6.1 ms, p99 10.8 ms; every step produced a new frame |
| Frames while blocked | at most 1 late arrival of the step's own frame; nothing new is rendered |
| Long wait in the gate | turns into a soft pause after `max_block_s` (2 s), so the window never stops answering the OS |

### Physics across clock modes

A scripted sequence (run right, jump, release, run left), three runs per mode, hero displacement at game times
0.2–1.0 s. Maximum deviation from the first realtime run: realtime 0.24, step-locked 0.10, accelerated (3×) 0.07
units. All modes end at the same position (3.32). Differences between modes are within realtime's own spread,
which comes from where a 1/60 s frame boundary falls relative to the probe times.

### Park state

Soft pause held for 30 s: game time advanced one frame (the pause takes effect on the next frame), hero and boss
health and positions unchanged, 1574 frames captured while parked, and game time resumed at 1.0 s per second.

### Reset loop

100 consecutive `reset.boss` calls with no manual step and **no failures**. Between resets the agent played a short
random fight; every 10th episode ended with the hero's death (health set to 1 through the test hook, then hit by
the boss), so 10 resets started from a death. Reset time (request to fight ready, hero in control, boss present):
median 1.13 s, p99 1.15 s, max 1.15 s. Resets from a death wait for the game's own dream return first; the times
above include them.

### Pixel HUD against mod values

`envs/hk/hud.py` finds the mask row in a full-health frame (no fixed coordinates) and counts filled masks. During
a 50 s fight with random play, 130 samples (taken at least 0.8 s after a hit, so the HUD animation has settled)
agreed with the mod's health in 129 (99.2%), over every health value from 9 to 1. The one mismatch read 2 masks at
health 1. The HUD draws its masks in about 3.5 s after the scene transition, so a pixel health source is not
valid at the very start of an episode.

## Consequences for M2

- `settle` (02 §2.1) for the mod sink: the step's frame arrives within about 11 ms (p99) in step-locked mode; in
  realtime mode use the arrival time of a frame newer than the consumption frame.
- Episodes reset in about 1.1 s, a small fraction of a fight.
- The env needs: the launcher (isolated tree, registry restore, focus return, send to back), `ModConnection`,
  `WgcFrameSource`, and the mod roles above; all exist as M0 code under `envs/hk/`.
- Language: the save's language (Chinese here) shows in boss title cards; scenarios should pin the language.
