# HKRLBridge protocol 0.4.0

Wire protocol between the helper mod (C#, `mods/HKRLBridge/src`) and the Python client
(`hollow_knight_rl_plus.envs.hk.mod.ModConnection`). Spec context: 08-helper-mod §3.

## Transport and framing

- TCP on `127.0.0.1` only (default port 47100; `HKRL_PORT` or the BepInEx config overrides it). One client at a
  time; a new connection replaces the old one. Unauthenticated by design: anything on the machine can connect.
- Each message: 4-byte little-endian length, then a UTF-8 JSON object. Maximum 16 MiB.
- JSON, not MessagePack, in 0.1.0: the measured message sizes and rates (one signal snapshot per frame at 60 fps,
  about 0.1 ms mod → Python) do not need a binary format. Switching later is a major protocol version.

## Common fields

| Field | Who | Meaning |
|---|---|---|
| `type` | both | message type |
| `id` | client | request id; the client numbers its messages |
| `re` | mod | the `id` this message answers; absent on pushed messages |
| `frame` | mod | `Time.frameCount` when the message was sent |
| `qpc` | mod | QueryPerformanceCounter in seconds; same clock as Python's `time.perf_counter()` on Windows |
| `ut` | mod | the game's unscaled time |

A failed request is answered with `{"type": "error", "reason": ...}`.

## Session

| Message | Reply | Notes |
|---|---|---|
| `hello {protocol, roles: [...], options: {...}}` | `hello {protocol, mod_version, game_version, unity_version, roles_available, roles, save_dir, actions, focused}` | A version mismatch (the major; major.minor while the major is 0) or an unknown role is an error. Roles not listed are off. |
| `ping` | `pong` | Answered on the socket thread, so it works while the game is blocked in a step. The client sends one per second. |
| `bye` | none | Turns every role off (vanilla behaviour). |
| `query` | `query {scene, focused, run_in_background, time_scale, capture_dt, target_fps, vsync, hero, game_state}` | Always available. |

Options: `mute` (bool), `heartbeat_timeout_s` (5), `recovery_grace_s` (30), `max_block_s` (2), `realtime_fps` (60),
`frame_share` (null; below; the hello reply then carries `frame_share {...}`).

**Frame share** (0.4.0). The observations. Option `frame_share {color, crop, size, pad, pad_value}`, every field
optional, set per connection (no rebuild or reinstall to change them):

| Field | Default | Meaning |
|---|---|---|
| `color` | `"rgb"` | `"gray"` (1 channel) or `"rgb"` (3 channels) |
| `crop` | null | `[x, y, w, h]` in screen pixels, from the top-left corner; must lie inside the screen |
| `size` | null | `[height, width]` to resize to; null keeps the crop's (or the screen's) size |
| `pad` | null | `[height, width]` to pad to, at least the image's size; the image is centred |
| `pad_value` | 0 | the padding's byte value |

At the end of each frame (in step-locked mode only a step's last frame) the mod copies the finished image, GUI
included, and prepares it on the GPU in a fixed order: crop, resize, gray (measured: docs/results/2026-11-19-mod-frame-prep.md). A resize halves each side while it is at least twice its
target (an exact average of each pixel pair when the side is even), then makes one bilinear copy to the target. Gray uses the game's own shader
`Hidden/ColorCorrectionCurvesSimple` at saturation 0 (Unity's luminance, 0.22 R + 0.707 G + 0.071 B). The image is
read back at once and written into a named shared-memory ring inside its padding, then a named auto-reset event is
set. An unknown field, a crop outside the screen, a pad smaller than the image, or GPU work the mod cannot set up
(e.g. the gray shader missing) fails the hello. The work is set up at the hello for the screen of that moment: if the
screen size changes later, the mod stops sharing frames (the client times out and reconnects).

The hello reply carries `frame_share {name, event, width, height, channels, slots, slot_bytes, bytes, screen}`
(`width`/`height` after padding; `screen` is `[height, width]`); `name` is `Local\hkrl_frames_<port>`. Ring layout,
little endian: a 64-byte header {u32 magic `0x52464B48` ("HKFR"), u32 version 2, u32 width, u32 height, u32 channels
(1 gray, 3 RGB), u32 slots, u64 slot_bytes, i64 latest_seq at offset 32}, then `slots` slots of {i64 seq (-1 while
being written), i64 frame (`Time.frameCount`), f64 qpc at the end of the frame, f64 qpc when written, width x height
x channels bytes, rows top to bottom}. Sequence `s` goes in slot `s mod slots`; the writer sets the slot's seq to -1,
writes, sets it to `s`, then latest_seq. A reader copies the slot named by latest_seq and accepts it only if the
slot's seq equals `s` before and after the copy. Every frame carries its game frame.

Roles: `background`, `input`, `signals`, `time`, `reset`. With none enabled the mod is inert. Save isolation is
not a role: it is on from launch (the game reads its save directory before any client connects).

**Recovery** (08 §6): on disconnect or heartbeat loss the mod releases all inputs and, if `time` is on, soft-pauses
the game. If no client says `hello` within `recovery_grace_s`, every role is turned off.

## input

| Message | Reply |
|---|---|
| `input.timeline {events: [{at, input, value}]}` | `input.ack {status: consumed\|failed\|superseded, frame}` |
| `input.release_all` | `input.ack {status: consumed}` |
| `input.debug` | current action values (diagnostics) |

- `input` is a logical input (`left right up down jump attack dash cast focus quick_cast super_dash dream_nail
  quick_map inventory menu confirm back`) or an axis (`move_x`, `move_y` in [-1, 1]).
- A new timeline releases everything held by the previous one, then applies its events at `at` seconds of the
  timeline clock (game time at 1x: frames x the fixed delta in `step_locked`/`accelerated`, unscaled wall time in
  `realtime`, frozen during a soft pause). Values stay held until the next timeline.
- `frame` of the `consumed` ack is the frame whose input update reads the timeline's first events.
- While the role is on, the hero's actions read only from the mod; physical keyboards and pads are ignored.

## signals

| Message | Reply / push |
|---|---|
| `signals.subscribe {every: n, enemies: bool}` | `signals.subscribed`; then a `signals` push at the end of every n-th frame |
| `signals.unsubscribe` | `signals.subscribed {every: 0}` |
| `signals.snapshot` | one `signals` message now |

`signals`: `time` (scaled game time), `time_scale`, `scene`, `hero {hp, hp_max, hp_blue, mp, mp_reserve, x, y, vx,
vy, state, dead, accepting_input}`, `enemies [{id, name, hp, x, y}]`, `input [names]`. A pushed snapshot with
`frame = F` is the state that frame F renders.

`input` (0.2.0) lists the logical inputs the hero's action set reads as pressed in that frame, whoever pressed them:
the player's keyboard or pad while the input role is off (demonstrations), the mod's timeline while it is on. A
press shorter than a frame is not seen; the game does not see it either.

Events (pushed as `{"type": "event", "name": ...}`): `hero_damaged {amount, hp, hp_blue}`, `hero_died {cause}`,
`enemy_hit {id, name, damage, hp}`, `enemy_died {id, name}`, `scene {scene}`, `soft_pause {reason}`, `soft_resume`.

`hero_died` is sent once per life: when a hit leaves no health (`cause: damage`) or when the game calls
`HeroController.Die` (`cause: die`). Godhome boss fights never call `Die`: the fatal hit leaves health at 0 and the
game respawns the hero at the save's bench with full health.

## time

| Message | Reply |
|---|---|
| `time.mode {mode: realtime}` | `time.mode` |
| `time.mode {mode: step_locked, fps}` | `time.stepped {reached}` once the gate holds |
| `time.mode {mode: accelerated, fps, scale}` | `time.mode` |
| `time.step {frames}` | `time.stepped {reached}`: the last frame of the step has completed |
| `time.pause` / `time.resume` | `time.paused` / `time.resumed` (soft pause) |

- `step_locked`: each frame advances game time by exactly `1/fps`; a gate at the start of every frame lets only
  requested frames through. Waiting in the gate is bounded by `max_block_s`, after which the mod soft-pauses.
- Soft pause: frames keep running and rendering, with the game's time scale held at 0 through its own
  `TimeManager`. It is the park state between episodes.
- `accelerated`: fixed `1/fps` game time per frame, frames paced at `fps x scale`.
- With the role on, `realtime` is capped at `realtime_fps`; unfocused, the game otherwise runs uncapped.

## reset

| Message | Reply (when done) |
|---|---|
| `reset.load_save {slot, timeout_s}` | `reset.ready {scene}`: from the title menu, load a slot of the isolated save folder and stand up from the bench |
| `reset.boss {scene, level, return_gate?, hp_full?, mp?, charms?, timeout_s}` | `reset.ready {scene, level, bosses, charms}`: start a Hall of Gods fight (level 0/1/2 = attuned/ascended/radiant); `charms` (charm numbers 1-40) replaces the equipped charms first, absent keeps the save's; the reply lists those equipped |
| `reset.statues` | the statues of the current scene |
| `reset.hero_hp {hp}` | test hook: set the hero's health |
| `reset.cancel` | abort a running reset |

Resets need frames to run and are refused in `step_locked` mode.
