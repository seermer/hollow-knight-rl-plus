# 08 — Helper mod

## 1. Decisions

| Topic | Decision |
|---|---|
| Allowed roles | Input injection + keep running in background; expose signals; reset automation; time control |
| Packaging | **One mod**, one socket protocol, every role behind a feature flag. All flags off = vanilla game behaviour |
| Source | Own mod in this repo (`mods/HKRLBridge/`, C#), versioned together with the Python side. A [BepInEx 5](https://github.com/BepInEx/BepInEx) plugin: the current game build (1.5.12620, Unity 6) is not supported by the older Hollow Knight Modding API (M0, 2026-11-17) |
| Isolation | RL launches load BepInEx from a separate tree (`<game>/HKRL/BepInEx`) holding only this plugin, so the user's own plugins never change what the policy sees and normal launches never load this one. Saves are redirected to an RL-only folder before the game reads them (fail closed); the game's registry settings are exported before launch and restored after exit |
| Observation purity | The policy still observes captured pixels only. The mod draws nothing on screen, and nothing it reports reaches acting modules unless explicitly allowed (§5) |

Every role maps to an existing framework slot, so each one can be replaced by a vanilla implementation independently:

| Mod role | Framework slot | Vanilla alternative |
|---|---|---|
| Input injection | `env.input = ModSocketSink` | `XInputPadSink`, `ForegroundKeyboardSink` |
| Keep running unfocused | `ModConnection` startup option; checked by `Watchdog` | Game's own behaviour, if M0 shows it keeps running |
| Signals (default reward source) | `env.signals.<name> = ModSignal(...)` | Pixel signal sources (HUD, soul gauge, hit detector) |
| Reset automation | `env.reset = ModReset` | `PixelResetMachine` (menu state machine over captured frames) |
| Time control | `env.clock = ModClock(mode=…)` | `RealtimeClock` |

## 2. Python side

```python
class ModConnection:                       # one per env; shared by every mod-backed part
    def open(self, flags: ModFlags) -> ModHello: ...   # handshake: protocol version, game version, enabled roles
    def request(self, msg: Message) -> Reply: ...       # request/response (reset, time control)
    def send(self, msg: Message) -> None: ...           # fire-and-forget (input timelines)
    def subscribe(self, topic: str) -> Stream: ...      # pushed data (signals, frame ticks)
    def health(self) -> ConnHealth: ...                 # heartbeat age, dropped messages
    def close(self) -> None: ...
```

- `HKEnv` builds a `ModConnection` only if some part needs it, and passes it to those parts through `EnvContext`. Parts declare `needs = ("helper_mod",)` and the roles they use; the build fails if the handshake reports a role disabled.
- Loss of connection is an env health failure: the watchdog invalidates the episode and attempts reconnection.

## 3. Protocol

| Aspect | Spec |
|---|---|
| Transport | Local only: TCP on `127.0.0.1` (port in config) or a Windows named pipe. Never binds to a non-loopback interface |
| Framing | Length-prefixed messages with a JSON body (protocol 0.1.0). M0 measured about 0.1 ms mod → Python for one snapshot per frame, so a binary body is not needed; changing it is a major version |
| Versioning | `protocol_version` (semver) in the handshake; major mismatch refuses to connect |
| Timestamps | Every message from the mod carries the game frame counter, the game's unscaled time, and a QueryPerformanceCounter timestamp, which is the clock of Python's `time.perf_counter()` and of WGC frame times, so signals, inputs and captured frames share one time base |
| Heartbeat | Both sides; on missed heartbeats the mod follows the recovery policy of §6 |

Message families (the schema lives in `mods/HKRLBridge/protocol/PROTOCOL.md`; generating it for both languages is deferred while the protocol is small):

| Family | Direction | Content |
|---|---|---|
| `hello` | both | versions, enabled roles, game version, bindings |
| `input.timeline` | py → mod | Submission id plus `InputTimeline` (buttons and axes, offsets in game time) |
| `input.ack` | mod → py | Submission id, status (`consumed` / `failed` / `superseded`), and the game frame counter on which the timeline started; this is what gives `ModSocketSink` its `consume` acknowledgement (02 §3.2) |
| `input.release_all` | py → mod | immediate release |
| `signals` | mod → py | per-frame or per-tick snapshot of subscribed signals |
| `events` | mod → py | discrete events (hit landed, damage taken, boss phase, death, win) |
| `reset.*` | py → mod | load scenario (e.g. a specific boss fight and difficulty), restart, return to a safe idle state |
| `time.*` | py → mod | pause, resume, step N frames, set time scale; replies carry the frame counter reached |

## 4. Roles in detail

### 4.1 Input and background running

- The mod applies timelines through the game's own input layer, so the game sees them as player input regardless of window focus. It replaces the binding evaluation of the hero's action set (InControl `PlayerAction.UpdateBindings`), so while the role is on the hero reads only the mod and physical devices are ignored, and it turns off the input library's suspend-in-background.
- Timeline offsets are in **game time at 1×**: frames × the fixed frame delta under `step_locked`/`accelerated`, unscaled wall time under `realtime`, frozen during a soft pause. Unity's unscaled time follows the wall clock even with a fixed frame delta, so it cannot serve.
- With the role enabled, the mod keeps the game simulating and rendering while unfocused. `WGC` capture still needs the window not minimised; the `Watchdog` reports minimisation.
- `ModSocketSink.capabilities = InputCapabilities(background_safe=True, axes=True, …)`.

### 4.2 Signals

- Signals are named and typed in the handshake, and each becomes a `SignalSource` with `provenance = "mod"` (02 §5.1, §5 below). Candidates: boss HP and max HP, player masks and soul, hit and damage events, boss state/phase, player position. The set is config; the protocol does not hard-code it, so new mod signals need a mod-side publisher and a config entry, nothing else.
- Default use: the reward reads mod signals (02 §5.2). They also serve as ground truth for evaluating pixel signal sources, and as labels for training learned pixel sources such as a hit detector.

### 4.3 Reset automation

- `ModReset` asks the mod to load a scenario directly and replies when the fight is ready, with the first frame counter of the episode. Scenario identifiers live in `conf/scenario/`.
- `PixelResetMachine` remains the vanilla implementation (menu state machine over captured frames), needed for evaluation on an unmodified game.

### 4.4 Time control

Three clock modes, all behind `StepClock`:

| Mode | Behaviour | Use |
|---|---|---|
| `realtime` | Game runs at 1×; clock paces decisions on wall time | Default for evaluation; matches the unmodified game |
| `step_locked` | Game paused between decisions; each env step = "apply input, advance N frames, pause". Capture waits for a frame at or after the reported frame counter | Removes real-time pressure: learning can run between any two steps; latency becomes exactly constant |
| `accelerated` | Game runs faster than 1× with paced decisions | More experience per hour, if rendering and capture keep up |

Realisation (M0): `step_locked` and `accelerated` fix the game time of every frame to `1/fps` (Unity `Time.captureDeltaTime`), so game behaviour does not depend on how long a frame took. `step_locked` adds a gate at the start of each frame that lets through only the frames a step asked for: while it waits the game neither simulates nor renders, and the last rendered frame is the step's result. `accelerated` paces frames at `fps × scale` (the game's own time scale is capped at 1 without cheats). A wait in the gate is bounded (`max_block_s`), after which the mod switches to a **soft pause**: frames keep rendering with the game's time scale held at 0 through its own `TimeManager`. The soft pause is also the park state (02 §2.2) and the recovery pause (§6).

Consequences recorded for later work:
- **Transfer.** `step_locked` and `accelerated` remove reaction-time pressure and the action delay the policy would face at 1×. Evaluation phases therefore default to `realtime`. Delay can be reproduced in `step_locked` with `action_delay_ticks` (02 §2.1) to keep the MDP close to real-time play.
- **Capture sync.** Every captured frame is tied to its game frame by a **frame marker**: the mod draws the frame counter into a 72 x 4 pixel strip in the bottom-right corner (PROTOCOL.md), and the env reads it and blanks it before the observation pipeline. In `step_locked` mode the env waits for the frame that shows the step's last frame; in `realtime` it takes the signal snapshot of the frame shown. M2 replaced a timing heuristic (the newest frame once none arrived for a few milliseconds), which picked an earlier frame of the step in 53 of 150 checks: the step's last frame reaches WGC up to about 20 ms after the mod reports it.
- **Frame share** (0.3.0, the `env=hk` default since 2026-11-18, [results](../results/2026-11-18-frame-source.md)). Instead of screen capture, the mod copies the finished frame at the end of the frame, shrinks it on the GPU to the observation size, reads it back and writes it into a shared-memory ring with its frame number (PROTOCOL.md). In `step_locked` mode only a step's last frame is shared. Frames carry their game frame, so no marker is drawn; they do not depend on the window being visible, so the game may stay minimised for a whole run, resets included (checked live 2026-11-18).
- **Learning in `realtime`.** Allowed with any trigger. The game keeps running while the learner updates, so the agent misses the frames of a long update; for long updates use the `AsyncDriver`, which learns alongside play.
- **Schedules.** With `step_locked`, the `sync_ratio` schedule template no longer has a tick budget to overrun, so `SyncDriver` can learn every k steps at any replay ratio. Nothing in 06-orchestration changes; only the driver's overrun warnings stop applying.
- **Physics.** Time scale and frame stepping must not change game behaviour. M0 replayed a scripted input sequence in each mode: the hero's trajectories agree within the run-to-run spread of realtime itself.

## 5. Privileged signals

Signals from the mod are information the pixels do not contain. The data contract tracks this so they cannot leak into the policy by accident:

- Every signal spec carries `meta.provenance` (an open set: `mod`, `pixel`, `clock`, `input`, `derived`, …; 01 §2) and `meta.privileged` (mod signals are privileged by default; `derived` inherits the most privileged input).
- Build-time rule: nothing on the acting path may require privileged keys: acting modules, acting-time prepare steps, the `ObsPipeline`, the selector, and the codec's `decode()` and `mask()` (01 §5 step 6). Learning-only modules (critics, auxiliary targets, reward functions) may, which keeps asymmetric actor-critic and privileged auxiliary losses possible.
- An explicit `allow_privileged_acting: true` exists for debugging and oracle baselines and is written into run metadata.

## 6. Safety and robustness

- All flags off ⇒ the mod is inert; this is tested.
- **Recovery policy** (one policy for disconnect, heartbeat loss, and focus/save events the mod cannot handle): the mod releases all inputs at once; if time control is on, it pauses the game so the fight state is kept for the Python side to decide (resume, or invalidate and reset). If no reconnection arrives within `recovery_grace_s` (config), or on a clean close, the mod restores normal time scale and unpauses, so the user is never left with a frozen game. Python treats any recovery as an env health event (watchdog), and the affected interval is invalidated (01 §4.4).
- The mod never writes save files except through the game's own flow, and only into its own save folder (§1 Isolation); scenario loading uses a slot of that folder configured per scenario.
- The protocol is loopback-only and unauthenticated by design; it is documented as such.

## 7. M0 checks for the mod

| Check | Pass criterion |
|---|---|
| Mod loads on the installed game version | Mod loads, handshake succeeds |
| Input reaches the game unfocused | Scripted timeline produces the expected movement with another app focused |
| Background running | Game keeps simulating and rendering while unfocused and covered |
| Signal alignment | Signal frame counters line up with captured frames (latency measured) |
| Reset | 100 consecutive resets without manual intervention |
| Time control | Step-locked and accelerated runs reproduce a scripted sequence's outcome; paused game still yields capturable frames |

Results: [M0 feasibility note](../results/2026-11-17-m0-feasibility.md); rerun with `scripts/m0_hk_feasibility.py` after game or mod updates.
