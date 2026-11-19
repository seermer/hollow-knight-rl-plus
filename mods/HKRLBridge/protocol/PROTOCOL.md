# HKRLBridge protocol 0.3.0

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
`frame_marker` (false; the hello reply then carries `frame_marker {cell, bits}`), `frame_share` (null; 0.3.0, below;
the hello reply then carries `frame_share {...}`).

**Frame marker.** With `frame_marker` on (and any role on), every rendered frame carries `Time.frameCount mod 2^bits`
in its bottom-right corner, drawn over the game's GUI: on the bottom row, right-aligned, cells of `cell` x `cell`
pixels, left to right a white guard cell, a black guard cell, then the bits, most significant first (white = 1).
Defaults: `cell` 4, `bits` 16, so 72 x 4 pixels. A captured frame is matched to its exact game frame, and so to
the signal snapshot and events of that frame; the client blanks the marker before using the image.

**Frame share** (0.3.0). Observations from the mod instead of screen capture. Option
`frame_share {size: [height, width] | null, readback: "sync" | "async", flip_y: false}`. At the end of each frame (in
step-locked mode only a step's last frame) the mod copies the finished image, GUI included, on the GPU, shrinks it to
`size` by repeated halving (a box filter, like an area resize; `null` keeps the screen's size), reads it back and
writes it into a named shared-memory ring, then sets a named auto-reset event. `sync` reads back at once (stalls the
GPU queue for the small copy); `async` requests the readback and polls it every frame and while the step-locked gate
holds the game. `flip_y` turns the image upside down (for a graphics API whose screen grab is bottom-up; on
D3D11, the game's default, it is top-down).

The hello reply carries `frame_share {name, event, width, height, channels, slots, slot_bytes, bytes, readback}`;
`name` is `Local\hkrl_frames_<port>`. Ring layout, little endian: a 64-byte header {u32 magic `0x52464B48` ("HKFR"),
u32 version 1, u32 width, u32 height, u32 channels (4, RGBA), u32 slots, u64 slot_bytes, i64 latest_seq at offset
32}, then `slots` slots of {i64 seq (-1 while being written), i64 frame (`Time.frameCount`), f64 qpc at the end of
the frame, f64 qpc when written, width x height x 4 bytes RGBA, rows top to bottom}. Sequence `s` goes in slot
`s mod slots`; the writer sets the slot's seq to -1, writes, sets it to `s`, then latest_seq. A reader copies the
slot named by latest_seq and accepts it only if the slot's seq equals `s` before and after the copy. Frames carry
their game frame, so no frame marker is needed.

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
| `reset.boss {scene, level, return_gate?, hp_full?, mp?, timeout_s}` | `reset.ready {scene, level, bosses}`: start a Hall of Gods fight (level 0/1/2 = attuned/ascended/radiant) |
| `reset.statues` | the statues of the current scene |
| `reset.hero_hp {hp}` | test hook: set the hero's health |
| `reset.cancel` | abort a running reset |

Resets need frames to run and are refused in `step_locked` mode.
