"""``HKEnv``: Hollow Knight boss fights as an ``EnvAdapter`` (spec 02).

The helper mod provides input (``ModSocketSink``), signals, events, resets, time and, by default, the frames
(``ModFrameSource``; ``WgcFrameSource`` captures the window instead). Swappable through config: the frame source,
the clock, the action codec, the observation pipeline, reward terms and termination rules.

Clock modes (08 §4.4):

- ``step_locked`` (training default): each step submits the timeline, then advances the game exactly
  ``frames_per_step`` frames while it is otherwise held in its frame gate. The observation is the last frame the
  step rendered, and the signals are the snapshot of that exact frame. Learning can run between any two steps.
- ``realtime`` (evaluation default): the game runs at 1x; the env sends the timeline right after the
  observation, then takes the first frame that arrives at or after the end of the tick and at least ``settle_s``
  after the game consumed the input (02 §2.1). Learning is allowed here too, but the game keeps running during an
  update; for long updates use the ``AsyncDriver``.

``input_mode="human"`` is for demonstrations (03 §6): the mod injects nothing (its input role stays off), the player
plays at the realtime clock, and ``step()`` ignores its action and only waits out the tick. Every record holds
``input/<name>``: what the game read as pressed during the tick before it, whoever pressed it.

Faults (lost connection, no frame, an input that was not consumed) end the episode as truncated with an
invalid final record (01 §4.4) through ``health()``; the next ``reset()`` recovers, relaunching the game if needed.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import torch
from tensordict import TensorDict

from ...core import keys as K
from ...core.env import EnvHealth
from ...core.keys import as_key, key_str
from ...core.reward import RewardFn, RewardTerm, Termination, TerminationRule, first_termination
from ...core.specs import Binary, Composite, Meta, Unbounded
from ..base.codecs import ActionCodec
from ..base.inputs import LOGICAL_INPUTS, InputTimeline
from ..base.obs import PixelObs
from . import parts
from .frames import HKFrames, ModFrames
from .mod import ModConnection, ModError

log = logging.getLogger(__name__)

ROLES = ["background", "input", "signals", "time", "reset"]
TITLE_SCENES = {"Pre_Menu_Intro", "Menu_Title", "Quit_To_Menu"}
TIME = Meta(provenance="clock")
SECONDS = Meta(provenance="clock", unit="s")


class EnvFault(RuntimeError):
    pass


class HKEnv:
    can_park = True

    def __init__(
        self,
        codec: ActionCodec,
        obs: PixelObs,
        reward: Mapping[str, RewardTerm | None],
        termination: Mapping[str, TerminationRule | None],
        scenario: Mapping[str, Any],
        clock: Literal["step_locked", "realtime"] = "step_locked",
        eval_clock: Literal["step_locked", "realtime"] | None = "realtime",
        fps: int = 60,
        frames_per_step: int = 4,
        settle_s: float = 0.005,
        stale_policy: Literal["invalidate", "repeat"] = "invalidate",
        frame_timeout_s: float = 1.0,
        ack_timeout_s: float = 2.0,
        reset_attempts: int = 3,
        launch: bool = True,
        game_dir: str | None = None,
        port: int = 47100,
        window: tuple[int, int] = (1280, 720),
        mod_options: Mapping[str, Any] | None = None,
        frames: HKFrames | None = None,
        input_mode: Literal["agent", "human"] = "agent",
    ) -> None:
        if input_mode not in ("agent", "human"):
            raise ValueError(f"unknown input_mode {input_mode!r}")
        self.input_mode = input_mode
        if input_mode == "human":
            clock = eval_clock = "realtime"  # a person plays in real time
        for c in (clock, eval_clock or clock):
            if c not in ("step_locked", "realtime"):
                raise ValueError(f"unknown clock mode {c!r}")
        if not codec.required_capabilities.axes <= parts.ModSocketSink.capabilities.axes:
            raise ValueError("the codec needs analog axes the input sink does not offer")
        self.codec, self.obs = codec, obs
        self._codec_reads = tuple(as_key(k) for k in getattr(codec, "requires_signals", ()))
        self.reward = RewardFn(reward)
        self.termination = {n: r for n, r in termination.items() if r is not None}
        self.scenario = dict(scenario)
        for k in ("scene", "level"):
            if k not in self.scenario:
                raise ValueError(f"scenario needs {k!r}")
        self.clock, self.fps, self.frames_per_step = clock, int(fps), int(frames_per_step)
        self.clocks = {"train": clock, "eval": eval_clock or clock}
        self.tick_s = self.frames_per_step / self.fps
        if stale_policy not in ("invalidate", "repeat"):
            raise ValueError(f"unknown stale_policy {stale_policy!r}")
        self.settle_s, self.stale_policy = float(settle_s), stale_policy
        self.frame_timeout_s, self.ack_timeout_s = float(frame_timeout_s), float(ack_timeout_s)
        self.reset_attempts = int(reset_attempts)
        self.launch, self.game_dir, self.port, self.window_size = launch, game_dir, int(port), tuple(window)
        # frames: where observations come from (envs/hk/frames.py): ModFrames (the mod shares each finished
        # frame, the default) or WgcFrames (screen capture). Measured: docs/results/2026-11-18-frame-source.md
        self.frames = frames if frames is not None else ModFrames()
        self.mod_options = {
            "mute": True,
            "realtime_fps": self.fps,
            "max_block_s": 2.0,
            "frame_marker": bool(self.frames.marker),
            **self.frames.mod_options(obs),
            **(mod_options or {}),
        }
        self._hello: dict = {}
        self._opened = False
        self.marker: Any = None

        self.action_spec = codec.action_spec
        self._obs_keys = [k for k, _ in obs.spec.leaves()]
        self.record_spec = self._record_spec()
        missing = [k for k in self.reward.requires if k not in self.record_spec]
        for rule in self.termination.values():
            missing += [k for k in rule.requires if k not in self.record_spec]
        if missing:
            names = sorted({K.key_str(k) for k in missing})
            raise ValueError(f"reward/termination read keys the env does not write: {names}")

        # runtime state (open() acquires it)
        self.mod: ModConnection | None = None
        self.feed: parts.ModFeed | None = None
        self.sink: parts.ModSocketSink | None = None
        self.capture: Any = None
        self.launcher: Any = None
        self.hwnd: int | None = None
        self._prev: TensorDict | None = None
        self._frame_index = 0
        self._t = 0
        self._boss = parts.BossTracker()
        self._fault: str | None = None
        self._fault_t: int | None = None
        self._tick_end = 0.0
        self._codec_state = codec.initial_state()
        self._episode: dict[str, float] = {}
        self.stats = {
            "resets": 0,
            "reset_failures": 0,
            "faults": 0,
            "stale": 0,
            "relaunches": 0,
            "focus_checks": 0,
            "focus_taken": 0,
            "marker_misses": 0,  # frames without a readable marker while stepping an episode
            "sync_frames": 0,
            "sync_marker_misses": 0,  # the same while catching capture up at a reset (harmless: frames skipped)
        }
        # decisions and seconds per clock. step_locked: time inside step() (what the game can do); realtime: time
        # between consecutive step() returns, agent included (the cadence the agent actually got)
        self._step_time: dict[str, list[float]] = {"step_locked": [0, 0.0], "realtime": [0, 0.0]}
        self._t_out: float | None = None

    # ---- specs ----------------------------------------------------------------------------------------

    def _record_spec(self) -> Composite:
        spec = Composite()
        for k, leaf in self.obs.spec.leaves():
            spec = spec.set((*K.OBS, *k), leaf)
        spec = spec.merge(parts.signals_spec())
        spec = (
            spec.set(K.REWARD, Unbounded(meta=Meta(provenance="derived", privileged=True)))
            .set(K.TERMINATED, Binary())
            .set(K.TRUNCATED, Binary())
            .set(K.VALID, Binary())
            .set(K.IS_INIT, Binary())
            .set(K.MASK_VALID_ACTION, Binary())
            .set(("time", "capture"), Unbounded((), torch.float64, meta=SECONDS))
            .set(("time", "frame"), Unbounded((), torch.int64, meta=TIME))
            .set(("time", "input_exec"), Unbounded((), torch.float64, meta=SECONDS))
            .set(("time", "input_frame"), Unbounded((), torch.int64, meta=TIME))
            .set(K.TIME_STALE, Binary(meta=TIME))
        )
        pressed = Meta(provenance="mod", privileged=True)
        for name in LOGICAL_INPUTS:  # what the game read as pressed during the tick before the record
            spec = spec.set((*K.INPUT, name), Binary(meta=pressed))
        for k, leaf in self.codec.state_spec.leaves():  # the codec state this record's action is decoded with
            spec = spec.set((*K.INPUT, "codec_state", *k), leaf.with_meta(provenance="input"))
        missing = [key_str(k) for k in self._codec_reads if k not in spec]
        if missing:
            raise ValueError(f"the codec's requires_signals {missing} are not in the record")
        privileged = any(spec[k].meta.privileged for k in self._codec_reads)
        for k, leaf in self._mask_spec().leaves():  # legal actions after this record (02 §4)
            spec = spec.set((*K.MASK, *k), leaf.with_meta(provenance="derived", privileged=privileged))
        return spec

    def _mask_spec(self) -> Composite:
        return getattr(self.codec, "mask_spec", None) or Composite()

    def _codec_signals(self, rec: TensorDict) -> TensorDict:
        """The record keys the codec declared in ``requires_signals``, and only those (02 §4)."""
        return rec.select(*self._codec_reads) if self._codec_reads else TensorDict({}, batch_size=[])

    def _obs_leaves(self, out: Any):
        """The observation pipeline returns one tensor (its spec's only leaf) or a TensorDict/mapping with exactly
        its spec's leaves."""
        keys = self._obs_keys
        if isinstance(out, torch.Tensor):
            if len(keys) != 1:
                raise ValueError(f"the observation pipeline returned one tensor but its spec has leaves {keys}")
            return [(keys[0], out)]
        td = out if isinstance(out, TensorDict) else TensorDict(dict(out), batch_size=[])
        norm = sorted((k,) if isinstance(k, str) else tuple(k) for k in td.keys(include_nested=True, leaves_only=True))
        if norm != sorted(keys):
            raise ValueError(f"the observation pipeline returned {norm}, its spec declares {sorted(keys)}")
        return [(k, td.get(k)) for k in keys]

    # ---- lifecycle ------------------------------------------------------------------------------------

    def open(self) -> None:
        if self.mod is not None:
            return
        self._opened = True
        if self.launcher is None:  # a reconnect keeps a game that is still running
            self._start_game()  # the game window opens in front; the user moves it back (alt+tab), nothing is automated
        try:
            self._connect()
        except BaseException:
            self._release()  # all or nothing: a retry starts from a clean state (the game is kept)
            raise

    def _connect(self) -> None:
        self.mod = ModConnection(port=self.port)
        self.feed = parts.ModFeed(self.mod)
        self.sink = parts.ModSocketSink(self.mod)
        roles = ROLES if self.input_mode == "agent" else [r for r in ROLES if r != "input"]
        hello = self.mod.open(roles, self.mod_options, timeout=120.0)
        self._hello = dict(hello)
        log.info("helper mod %s, game %s", hello.get("mod_version"), hello.get("game_version"))
        if hello.get("frame_marker"):
            from .capture import FrameMarker

            self.marker = FrameMarker(int(hello["frame_marker"]["cell"]), int(hello["frame_marker"]["bits"]))
        self.hwnd = self._find_window()
        scene = self.mod.request({"type": "query"})["scene"]
        if scene in TITLE_SCENES:
            slot = int(self.scenario.get("save_slot", 1))
            self.mod.request({"type": "reset.load_save", "slot": slot, "timeout_s": 150}, timeout=160.0)
        self.mod.request({"type": "signals.subscribe", "every": 1, "enemies": True})
        self.capture = self._open_capture(self.hwnd)
        self._frame_index, self._last_frame = 0, None  # frame indices restart with every capture session
        self.capture.next_after(0, timeout=5.0)  # the first frame proves capture works

    # The three OS-facing pieces; tests replace them.
    def _start_game(self) -> None:
        from .capture import ensure_dpi_aware
        from .install import Layout, find_game_dir
        from .launcher import GameLauncher, LaunchOptions

        ensure_dpi_aware()
        if self.launch:
            layout = Layout(Path(self.game_dir) if self.game_dir else find_game_dir())
            opts = LaunchOptions(port=self.port, width=self.window_size[0], height=self.window_size[1])
            self.launcher = GameLauncher(layout, opts)
            self.launcher.start()

    def _find_window(self) -> int:
        from .launcher import find_window

        if self.launcher is None:
            hwnd = find_window()
        elif self.input_mode == "human":
            hwnd = self.launcher.window(timeout=60.0)
        else:
            hwnd = self.launcher.send_to_back(timeout=60.0)
        if not hwnd:
            raise EnvFault("no Hollow Knight window found")
        self._place_window(hwnd)
        return hwnd

    def _place_window(self, hwnd: int) -> None:
        """Training keeps the game behind the user's windows; a person recording demonstrations gets it in front."""
        from .launcher import bring_to_front, restore_in_background

        if self.input_mode == "human":
            bring_to_front(hwnd)
        else:
            restore_in_background(hwnd)

    def _open_capture(self, hwnd: int) -> Any:
        return self.frames.open(hwnd, self._hello)

    def _restore_window(self) -> None:
        assert self.hwnd is not None
        self._place_window(self.hwnd)

    def close(self) -> None:
        self._release()
        if self.launcher is not None:
            self.launcher.stop()
            self.launcher = None

    def _release(self) -> None:
        """Drop the mod connection and the capture; the game keeps running."""
        if self.mod is not None:
            try:
                self._release_inputs()
                self.mod.request({"type": "time.mode", "mode": "realtime"}, timeout=2.0)
            except (ModError, OSError):
                pass
            self.mod.close()
            self.mod = None
        if self.capture is not None:
            self.capture.close()
            self.capture = None
        self.hwnd = None

    def _recover(self, restart: bool = False) -> None:
        """Reconnect, or relaunch the game if it is gone (or ``restart``: stuck in a state resets cannot leave)."""
        game_gone = self.launcher is not None and (self.launcher.proc is None or self.launcher.proc.poll() is not None)
        mod_lost = self.mod is None or self.capture is None or not self.mod.health().connected
        if not (game_gone or mod_lost or restart):
            return
        log.warning("recovering: %s", "restarting the game" if restart or game_gone else "reconnecting")
        self.stats["relaunches"] += int(game_gone or restart)
        if game_gone or restart:
            self.close()
        else:
            self._release()  # reconnect to the running game: no relaunch
        self.open()

    def park(self) -> None:
        """Hold the game (soft pause, 08 §4.4) so idling for any time has no effect on the next episode."""
        if self.mod is None:
            return
        try:
            self._release_inputs()
            self.mod.request({"type": "time.pause"})
        except ModError as e:
            log.warning("park failed: %s", e)

    def set_mode(self, mode: Literal["train", "eval"]) -> None:
        """Training and evaluation may use different clocks (08 §4.4: evaluate at 1x); applies at the next reset."""
        self._next_clock = self.clocks[mode]

    _next_clock: str | None = None

    def health(self) -> EnvHealth:
        if self._fault is not None:
            return EnvHealth(False, self._fault, self._fault_t)
        return EnvHealth()

    # ---- episode ----------------------------------------------------------------------------------------

    def reset(self) -> TensorDict:
        if not self._opened:
            raise RuntimeError("HKEnv.open() must be called before reset")
        err: Exception | None = None
        before, launches = self._foreground(), self.stats["relaunches"]
        for attempt in range(self.reset_attempts):
            try:
                if attempt or self._fault is not None or self.mod is None:  # mod None: an earlier open failed
                    self._recover(restart=attempt >= 2 and self.launcher is not None)  # stuck game: restart it
                rec = self._reset_once()
                if (
                    self.stats["relaunches"] == launches and self.input_mode == "agent"
                ):  # a (re)launched game opens in front, like at open()
                    self._check_focus(before)
                return rec
            except (ModError, EnvFault, TimeoutError, OSError) as e:
                err = e
                self.stats["reset_failures"] += 1
                log.warning("reset attempt %d failed: %s", attempt + 1, e)
        raise EnvFault(f"reset failed {self.reset_attempts} times: {err}")

    def _reset_once(self) -> TensorDict:
        assert self.mod is not None and self.feed is not None and self.sink is not None and self.hwnd
        self._fault = self._fault_t = None
        if self._next_clock is not None:
            self.clock, self._next_clock = self._next_clock, None
        self._release_inputs()
        self.mod.request({"type": "time.mode", "mode": "realtime"})  # resets need frames to run; leaves a pause
        if self.frames.needs_visible and self.capture.minimised():
            self._restore_window()
        sc = self.scenario
        req = {"type": "reset.boss", "scene": sc["scene"], "level": int(sc["level"])}
        req |= {k: sc[k] for k in ("hp_full", "mp", "return_gate") if k in sc}
        timeout = float(sc.get("timeout_s", 60.0))
        ready = self.mod.request({**req, "timeout_s": timeout}, timeout=timeout + 10.0)
        self._boss = parts.BossTracker.from_ready(ready.get("bosses") or [])
        if not self._boss.hp:
            raise EnvFault(f"reset.ready listed no bosses for {sc['scene']}")
        self.feed.discard_before(int(ready["frame"]))
        if self.clock == "step_locked":
            self.mod.request({"type": "time.mode", "mode": "step_locked", "fps": self.fps})
            frame, snap = self._sync_capture()
        else:
            frame = self.capture.next_after(self._frame_index, t_min=time.perf_counter(), timeout=self.frame_timeout_s)
            snap = self._snapshot_of(frame)
            self._tick_end = frame.t_arrival
        self.feed.take_events(upto_frame=int(snap["frame"]))  # nothing before the episode counts
        self._t = 0
        self._codec_state = self.codec.initial_state()
        self._episode = {"clock/realtime": float(self.clock == "realtime")}
        self.stats["resets"] += 1
        rec = self._record(frame, snap, [], init=True, input_exec=(float("nan"), -1), pressed=set())
        rec.set(K.REWARD, torch.zeros(()))
        self._prev = rec
        self._t_out = time.perf_counter()
        return rec.unsqueeze(0).clone()

    def step(self, action: TensorDict) -> TensorDict:
        if self._prev is None or self.mod is None:
            raise RuntimeError("step() before reset()")
        assert self.sink is not None and self.feed is not None
        act = action.get(K.ACTION)
        act = act.reshape(-1)[0] if act.batch_dims else act
        signals = self._codec_signals(self._prev)
        timeline, self._codec_state = self.codec.decode(act, signals, self._codec_state, self.tick_s)
        self._t += 1
        t0 = time.perf_counter()
        before = int(self._prev["time", "frame"])
        try:
            if self.input_mode == "human":
                frame, snap, events, exec_ = self._step_human()
            elif self.clock == "step_locked":
                frame, snap, events, exec_ = self._step_locked(timeline)
            else:
                frame, snap, events, exec_ = self._step_realtime(timeline)
        except (ModError, EnvFault, TimeoutError, OSError) as e:
            return self._faulted(str(e))
        if snap.get("scene") not in (None, self.scenario["scene"]):  # fights end by death or win, not by leaving
            return self._faulted(f"left the boss scene for {snap.get('scene')}")
        now = time.perf_counter()
        acc = self._step_time[self.clock]
        acc[0] += 1
        acc[1] += now - (self._t_out if self.clock == "realtime" and self._t_out is not None else t0)
        self._t_out = now
        pressed = self.feed.pressed_between(before, int(snap["frame"]))
        rec = self._record(frame, snap, events, init=False, input_exec=exec_, pressed=pressed)
        return self._finish(rec).unsqueeze(0).clone()

    def _step_human(self):
        """Demonstrations: nothing is sent; wait out the tick and take the first frame after it."""
        assert self.feed is not None
        self._tick_end += self.tick_s
        now = time.perf_counter()
        if now > self._tick_end + self.tick_s:
            self._tick_end = now
        elif now < self._tick_end:
            time.sleep(self._tick_end - now)
        frame = self._frame(lambda: self.capture.next_after(self._frame_index, self._tick_end, self.frame_timeout_s))
        snap = self._snapshot_of(frame)
        events = self.feed.take_events(upto_frame=int(snap["frame"]))
        return frame, snap, events, (None, None)

    def _release_inputs(self) -> None:
        """Release what the mod holds; in human mode the mod injects nothing (its input role is off)."""
        if self.input_mode == "agent" and self.sink is not None:
            self.sink.release_all()

    def _step_locked(self, timeline: InputTimeline):
        assert self.mod is not None and self.sink is not None and self.feed is not None
        sid = self.sink.submit(timeline)
        rep = self.mod.request({"type": "time.step", "frames": self.frames_per_step}, timeout=self.ack_timeout_s)
        receipt = self.sink.receipt(sid, timeout=self.ack_timeout_s)
        if receipt.status != "consumed":
            raise EnvFault(f"input not consumed: {receipt.status} {receipt.error or ''}".strip())
        frame, snap = self._locked_frame(int(rep["reached"]))
        events = self.feed.take_events(upto_frame=int(snap["frame"]))
        return frame, snap, events, (receipt.t_consumed, receipt.frame_index)

    def _step_realtime(self, timeline: InputTimeline):
        assert self.sink is not None and self.feed is not None
        sid = self.sink.submit(timeline)
        receipt = self.sink.receipt(sid, timeout=self.ack_timeout_s)
        if receipt.status != "consumed" or receipt.t_consumed is None:
            raise EnvFault(f"input not consumed: {receipt.status} {receipt.error or ''}".strip())
        self._tick_end += self.tick_s
        now = time.perf_counter()
        if now > self._tick_end + self.tick_s:  # overran by a whole tick: restart the cadence from now
            self._tick_end = now
        elif now < self._tick_end:
            time.sleep(self._tick_end - now)
        t_min = max(receipt.t_consumed + self.settle_s, self._tick_end)
        frame = self._frame(lambda: self.capture.next_after(self._frame_index, t_min, self.frame_timeout_s))
        snap = self._snapshot_of(frame)
        events = self.feed.take_events(upto_frame=int(snap["frame"]))
        return frame, snap, events, (receipt.t_consumed, receipt.frame_index)

    # ---- frame identity ---------------------------------------------------------------------------------

    def _read_marker(self, frame, near: int) -> int | None:
        """The game frame a captured frame shows, from the mod's marker (None without one); blanks the marker."""
        if isinstance(frame, _Stale):
            return None
        if getattr(frame, "game_frame", None) is not None:  # mod frames say which frame they show
            return int(frame.game_frame)
        if self.marker is None:
            return None
        value = self.marker.read(frame.pixels)
        if value is None:
            self.stats["marker_misses"] += 1
            return None
        self.marker.blank(frame.pixels)
        return self.marker.unwrap(value, near)

    def _sync_capture(self, tries: int = 10, wait_s: float = 0.25):
        """Right after switching to step_locked, capture can lag the game by a frame for a while (M2: the newest
        captured frame showed ``reached - 1`` in about half the resets). Step one frame at a time until a captured
        frame shows the stepped frame; that frame is the episode's first observation."""
        assert self.mod is not None
        err: Exception | None = None
        misses = self.stats["marker_misses"]
        try:
            for i in range(tries):
                rep = self.mod.request({"type": "time.step", "frames": 1}, timeout=self.ack_timeout_s)
                self.stats["sync_frames"] += 1
                try:
                    return self._locked_frame(int(rep["reached"]), timeout=wait_s)
                except EnvFault as e:
                    err = e
            raise EnvFault(f"capture did not catch up with the stepped game in {tries} frames: {err}")
        finally:  # frames skipped while catching up are not observations: count their misses apart
            self.stats["sync_marker_misses"] += self.stats["marker_misses"] - misses
            self.stats["marker_misses"] = misses

    def _locked_frame(self, reached: int, timeout: float | None = None):
        """Step-locked: the frame that shows game frame ``reached`` (the step's last), and its snapshot. Without a
        marker (or mod frames, which carry their frame), the newest frame once no newer one arrives for
        ``settle_s``."""
        if self.marker is None and not self.frames.exact:
            frame = self._frame(lambda: self.capture.settled(self._frame_index, self.settle_s, self.frame_timeout_s))
            return frame, self.feed.at_frame(reached, self.frame_timeout_s)

        from .capture import FrameTimeout

        limit = self.frame_timeout_s if timeout is None else timeout

        def find():
            deadline = time.perf_counter() + limit
            prev, seen = self._frame_index, []
            while True:
                try:
                    f = self.capture.next_after(prev, timeout=max(0.0, deadline - time.perf_counter()))
                except FrameTimeout:
                    latest = self.capture.latest()
                    raise FrameTimeout(
                        f"no frame showing game frame {reached} within {limit}s; frames seen "
                        f"showed {seen[-5:]}, latest capture index {getattr(latest, 'index', None)} (waited after "
                        f"{self._frame_index})"
                    ) from None
                shown = self._read_marker(f, reached)
                seen.append(shown)
                if shown is not None and shown > reached:  # step-locked: pixels and signals must be one frame
                    raise EnvFault(f"captured frame shows game frame {shown}, the step reached {reached}")
                if shown == reached:
                    return f
                prev = f.index

        frame = self._frame(find)  # the pixels show frame `reached` exactly: the signals must be its own too
        return frame, self.feed.at_frame(reached, self.frame_timeout_s)

    def _snapshot_of(self, frame):
        """Realtime: the snapshot of the exact frame shown (by marker), else the newest one sent before arrival."""
        assert self.feed is not None
        near = int(self.feed.snaps[-1]["frame"]) if self.feed.snaps else 0
        shown = self._read_marker(frame, near)
        if shown is not None:
            return self.feed.at_frame(shown, self.frame_timeout_s)
        return self.feed.before(frame.t_arrival, self.frame_timeout_s)

    def _frame(self, get):
        from .capture import FrameTimeout

        try:
            return get()
        except FrameTimeout as e:
            if self.stale_policy != "repeat" or self._last_frame is None:
                raise EnvFault(f"no new frame within frame_timeout_s: {e}") from None
            self.stats["stale"] += 1
            return _Stale(self._last_frame)

    def _record(
        self,
        frame,
        snap,
        events,
        init: bool,
        input_exec: tuple[float | None, int | None],
        pressed: set[str] | frozenset[str] = frozenset(),
    ) -> TensorDict:
        self._last_frame = frame
        stale = isinstance(frame, _Stale)
        if not stale:
            self._frame_index = frame.index
        obs = self.obs(frame.pixels)
        boss = self._boss.update(snap, events)
        hero = parts.hero_values(snap)
        if hero is None:  # no hero this frame (scene transition): hold the last values
            hero = {
                f: float(self._prev["signals", "hero", f]) if self._prev is not None else 0.0 for f in parts.HERO_FIELDS
            }
        values = {
            **{("signals", "hero", f): v for f, v in hero.items()},
            **{("signals", "boss", f): boss[f] for f in parts.BOSS_FIELDS},
            ("events", "boss_damage"): boss["boss_damage"],
            ("events", "boss_killed"): boss["boss_killed"],
            **{("events", f): v for f, v in parts.hero_events(events).items()},
            ("signals", "clock", "t"): self._t * self.tick_s,
        }
        rec = TensorDict({}, batch_size=[])
        for k, v in self._obs_leaves(obs):
            rec.set((*K.OBS, *k), v)
        for key, v in values.items():
            leaf = self.record_spec[key]
            rec.set(key, torch.tensor(bool(v) if leaf.dtype == torch.bool else v, dtype=leaf.dtype))
        t_exec, f_exec = input_exec
        rec.set(("time", "capture"), torch.tensor(frame.t_arrival, dtype=torch.float64))
        rec.set(("time", "frame"), torch.tensor(int(snap["frame"]), dtype=torch.int64))
        rec.set(("time", "input_exec"), torch.tensor(float("nan") if t_exec is None else t_exec, dtype=torch.float64))
        rec.set(("time", "input_frame"), torch.tensor(-1 if f_exec is None else int(f_exec), dtype=torch.int64))
        rec.set(K.TIME_STALE, torch.tensor(stale))
        for k in (K.TERMINATED, K.TRUNCATED):
            rec.set(k, torch.tensor(False))
        rec.set(K.VALID, torch.tensor(True))
        rec.set(K.IS_INIT, torch.tensor(init))
        rec.set(K.MASK_VALID_ACTION, torch.tensor(True))
        for name in LOGICAL_INPUTS:
            rec.set((*K.INPUT, name), torch.tensor(name in pressed))
        for k, _ in self.codec.state_spec.leaves():
            rec.set((*K.INPUT, "codec_state", *k), self._codec_state.get(k).clone())
        mask_spec = self._mask_spec()
        if not mask_spec.is_empty():  # with the codec state the next decode() uses
            legal = self.codec.mask(self._codec_signals(rec), self._codec_state)
            if legal is None:
                raise ValueError("the codec declares mask_spec but mask() returned None")
            for k, _ in mask_spec.leaves():
                rec.set((*K.MASK, *k), legal.get(k))
        return rec

    def _finish(self, rec: TensorDict) -> TensorDict:
        assert self._prev is not None
        prev, cur = self._prev.unsqueeze(0), rec.unsqueeze(0)
        terms = self.reward.parts(prev, cur)
        rec.set(K.REWARD, sum((v[0] for v in terms.values()), torch.zeros(())))
        for name, v in terms.items():
            self._episode[f"reward/{name}"] = self._episode.get(f"reward/{name}", 0.0) + float(v[0])
        end: Termination | None = first_termination(self.termination, rec, self._t)
        if end is not None:
            rec.set(K.TERMINATED if end.kind == "terminated" else K.TRUNCATED, torch.tensor(True))
            rec.set(K.MASK_VALID_ACTION, torch.tensor(False))
            self._episode[f"end/{end.reason}"] = 1.0
            self._release_inputs()
        self._prev = rec
        return rec

    def _faulted(self, reason: str) -> TensorDict:
        """An invalid final record (01 §4.4): the collector reads ``health()`` and ends the episode."""
        log.warning("env fault at t=%d: %s", self._t, reason)
        self.stats["faults"] += 1
        self._fault, self._fault_t = reason, self._t
        self._episode["end/fault"] = 1.0
        self._release_inputs()
        assert self._prev is not None
        rec = self._prev.clone()
        rec.set(K.IS_INIT, torch.tensor(False))
        rec.set(K.REWARD, torch.zeros(()))
        rec.set(K.VALID, torch.tensor(False))
        rec.set(K.TRUNCATED, torch.tensor(True))
        rec.set(K.MASK_VALID_ACTION, torch.tensor(False))
        return rec.unsqueeze(0)

    @staticmethod
    def _foreground() -> int:
        import ctypes

        return int(ctypes.windll.user32.GetForegroundWindow() or 0)

    def _check_focus(self, before: int) -> None:
        """The env must never take the user's focus. Counted when the game window became the foreground window
        during a reset; launching the game (open, restarts) brings it to the front and does not count, and neither
        does the user clicking on the game."""
        if not self.hwnd:
            return
        self.stats["focus_checks"] += 1
        self.stats["focus_taken"] += int(before != self.hwnd and self._foreground() == self.hwnd)

    def run_info(self) -> dict[str, float]:
        """Run-level health for acceptance checks (00 §6 M2): resets, faults, decision rates, focus."""
        s = self.stats
        attempts = s["resets"] + s["reset_failures"]
        out = {k: float(v) for k, v in s.items()}
        out["reset_success_rate"] = s["resets"] / attempts if attempts else 1.0
        for clock, (n, secs) in self._step_time.items():
            if n:
                out[f"decisions_per_s/{clock}"] = n / secs
        return out

    def episode_info(self) -> dict[str, float]:
        """Per-episode extras for the episode summary: reward per term, how the episode ended, boss HP left."""
        info = dict(self._episode)
        info["boss_hp_frac"] = self._boss.frac
        info["win"] = float(self._boss.killed)
        return info

    _last_frame: Any = None


class _Stale:
    """The previous frame reused under ``stale_policy: repeat``."""

    def __init__(self, frame) -> None:
        f = frame.frame if isinstance(frame, _Stale) else frame
        self.frame, self.pixels, self.t_arrival, self.index = f, f.pixels, f.t_arrival, f.index
