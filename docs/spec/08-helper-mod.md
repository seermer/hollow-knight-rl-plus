# 08 — Helper mod

## 1. Decisions

| Topic | Decision |
|---|---|
| Allowed roles | Input injection + keep running in background; expose signals; reset automation; time control |
| Packaging | **One mod**, one socket protocol, every role behind a feature flag. All flags off = vanilla game behaviour |
| Source | Own mod in this repo (`mods/HKRLBridge/`, C#, on the [Hollow Knight Modding API](https://github.com/hk-modding/api)), versioned together with the Python side |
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
| Framing | Length-prefixed messages; MessagePack body (JSON allowed in debug mode) |
| Versioning | `protocol_version` (semver) in the handshake; major mismatch refuses to connect |
| Timestamps | Every message from the mod carries the game frame counter and the game's unscaled time, so Python can align signals and inputs with captured frames |
| Heartbeat | Both sides; on missed heartbeats the mod follows the recovery policy of §6 |

Message families (names illustrative; the schema lives in `mods/HKRLBridge/protocol/` and is generated for both languages):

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

- The mod applies timelines through the game's own input layer, so the game sees them as player input regardless of window focus. Exactly where to hook (the game's action set or a virtual device in its input library) is an implementation detail to confirm in M0.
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
| `accelerated` | Game runs at time scale s > 1 with paced decisions | More experience per hour, if rendering and capture keep up |

Consequences recorded for later work:
- **Transfer.** `step_locked` and `accelerated` remove reaction-time pressure and the action delay the policy would face at 1×. Evaluation phases therefore default to `realtime`. Delay can be reproduced in `step_locked` with `action_delay_ticks` (02 §2.1) to keep the MDP close to real-time play.
- **Capture sync.** In `step_locked` mode the env must tie a captured frame to a frame counter; the mod reports the counter, and the `FrameSource` waits until a newer frame than the last step arrives. Whether a paused Unity game still presents frames to WGC is an M0 check.
- **Schedules.** With `step_locked`, the `sync_ratio` schedule template no longer has a tick budget to overrun, so `SyncDriver` can learn every k steps at any replay ratio. Nothing in 06-orchestration changes; only the driver's overrun warnings stop applying.
- **Physics.** Time scale and frame stepping are assumed not to change game behaviour; verified in M0 by replaying a scripted input sequence in each mode and comparing outcomes.

## 5. Privileged signals

Signals from the mod are information the pixels do not contain. The data contract tracks this so they cannot leak into the policy by accident:

- Every signal spec carries `meta.provenance` (an open set: `mod`, `pixel`, `clock`, `input`, `derived`, …; 01 §2) and `meta.privileged` (mod signals are privileged by default; `derived` inherits the most privileged input).
- Build-time rule: nothing on the acting path may require privileged keys: acting modules, acting-time prepare steps, the `ObsPipeline`, the selector, and the codec's `decode()` and `mask()` (01 §5 step 6). Learning-only modules (critics, auxiliary targets, reward functions) may, which keeps asymmetric actor-critic and privileged auxiliary losses possible.
- An explicit `allow_privileged_acting: true` exists for debugging and oracle baselines and is written into run metadata.

## 6. Safety and robustness

- All flags off ⇒ the mod is inert; this is tested.
- **Recovery policy** (one policy for disconnect, heartbeat loss, and focus/save events the mod cannot handle): the mod releases all inputs at once; if time control is on, it pauses the game so the fight state is kept for the Python side to decide (resume, or invalidate and reset). If no reconnection arrives within `recovery_grace_s` (config), or on a clean close, the mod restores normal time scale and unpauses, so the user is never left with a frozen game. Python treats any recovery as an env health event (watchdog), and the affected interval is invalidated (01 §4.4).
- The mod never writes save files except through the game's own flow; scenario loading uses a dedicated save slot configured per scenario.
- The protocol is loopback-only and unauthenticated by design; it is documented as such.

## 7. M0 checks for the mod

| Check | Pass criterion |
|---|---|
| Modding API loads on the installed game version | Mod loads, handshake succeeds |
| Input reaches the game unfocused | Scripted timeline produces the expected movement with another app focused |
| Background running | Game keeps simulating and rendering while unfocused and covered |
| Signal alignment | Signal frame counters line up with captured frames (latency measured) |
| Reset | 100 consecutive resets without manual intervention |
| Time control | Step-locked and accelerated runs reproduce a scripted sequence's outcome; paused game still yields capturable frames |
