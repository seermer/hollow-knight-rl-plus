"""A fake Hollow Knight for env tests: a loopback server speaking the helper-mod protocol with step-locked
semantics, and a frame source fed by it.

Dynamics: a tapped ``attack`` costs the boss 100 HP (an ``enemy_hit`` event), the boss dies at 0 (an
``enemy_died`` event); the hero loses one mask every ``hurt_every`` frames and dies at 0. Frames carry the game
frame number in their pixels.
"""

from __future__ import annotations

import ctypes
import itertools
import json
import mmap
import os
import socket
import struct
import sys
import threading
import time

import numpy as np

from hollow_knight_rl_plus.envs.hk.capture import CapturedFrame, FrameMarker, FrameTimeout

MARKER = FrameMarker()
HEADER, SLOT_HEADER, MAGIC = 64, 32, 0x52464B48  # the frame ring (mods/HKRLBridge/src/FrameShare.cs)

if sys.platform == "win32":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateEventW.restype = ctypes.c_void_p
    _k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
    _k32.SetEvent.argtypes = [ctypes.c_void_p]
    _k32.CloseHandle.argtypes = [ctypes.c_void_p]

_names = itertools.count()


class RingWriter:
    """What the mod writes: header, slots of {seq, frame, qpc_end, qpc_written, RGBA pixels}, then the event."""

    def __init__(self, w=8, h=4, slots=3):
        self.w, self.h, self.slots = w, h, slots
        self.slot_bytes = SLOT_HEADER + w * h * 4
        self.name = f"Local\\hkrl_test_{os.getpid()}_{next(_names)}"
        self.bytes = HEADER + slots * self.slot_bytes
        self.mm = mmap.mmap(-1, self.bytes, tagname=self.name)
        struct.pack_into("<6IQq", self.mm, 0, MAGIC, 1, w, h, 4, slots, self.slot_bytes, 0)
        self.event = _k32.CreateEventW(None, 0, 0, self.name + "_evt")
        self.seq = 0

    def info(self, **over):
        d = {
            "name": self.name,
            "event": self.name + "_evt",
            "width": self.w,
            "height": self.h,
            "channels": 4,
            "slots": self.slots,
            "slot_bytes": self.slot_bytes,
            "bytes": self.bytes,
            "readback": "sync",
        }
        d.update(over)
        return d

    def write(self, frame: int, rgba: np.ndarray, qpc: float = 1.0) -> None:
        s = self.seq + 1
        off = HEADER + (s % self.slots) * self.slot_bytes
        struct.pack_into("<q", self.mm, off, -1)
        self.mm[off + SLOT_HEADER : off + self.slot_bytes] = np.ascontiguousarray(rgba, np.uint8).tobytes()
        struct.pack_into("<qdd", self.mm, off + 8, frame, qpc, qpc + 0.001)
        struct.pack_into("<q", self.mm, off, s)
        struct.pack_into("<q", self.mm, 32, s)
        self.seq = s
        _k32.SetEvent(self.event)

    def close(self):
        _k32.CloseHandle(self.event)
        self.mm.close()


def draw_marker(px: np.ndarray, frame_no: int, marker: FrameMarker = MARKER) -> None:
    """What the mod's FrameMarker draws (mods/HKRLBridge/src/FrameMarker.cs)."""
    c, n = marker.cell, marker.bits
    value = frame_no & ((1 << n) - 1)
    x0 = px.shape[1] - marker.width
    for i in range(n + 2):
        white = i == 0 or (i >= 2 and (value >> (n - 1 - (i - 2))) & 1)
        px[-c:, x0 + i * c : x0 + (i + 1) * c, :3] = 255 if white else 0


class FakeCapture:
    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._latest: CapturedFrame | None = None
        self._n = 0
        self.marker = False

    def present(self, frame_no: int) -> None:
        with self._cv:
            self._n += 1
            px = np.full((72, 128, 4), frame_no % 256, dtype=np.uint8)
            if self.marker:
                draw_marker(px, frame_no)
            t = time.perf_counter()
            self._latest = CapturedFrame(self._n, t, t, px)
            self._cv.notify_all()

    def next_after(self, prev_index: int, t_min: float = 0.0, timeout: float = 1.0) -> CapturedFrame:
        with self._cv:
            ok = self._cv.wait_for(
                lambda: (
                    self._latest is not None and self._latest.index > prev_index and self._latest.t_arrival >= t_min
                ),
                timeout,
            )
            if not ok:
                raise FrameTimeout("fake: no frame")
            assert self._latest is not None
            return self._latest

    def settled(self, prev_index: int, quiet_s: float, timeout: float = 1.0) -> CapturedFrame:
        f = self.next_after(prev_index, timeout=timeout)
        while True:
            try:
                f = self.next_after(f.index, timeout=quiet_s)
            except FrameTimeout:
                return f

    def minimised(self) -> bool:
        return False

    def close(self) -> None:
        pass


class FakeGame:
    def __init__(self, hurt_every: int = 10_000, boss_hp: int = 900) -> None:
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        self.capture = FakeCapture()
        self.hurt_every, self.boss_hp0 = hurt_every, boss_hp
        self.frame = 100
        self.mode = "realtime"
        self.hero_hp, self.boss_hp = 9, boss_hp
        self.timeline: list[dict] = []
        self.pending: dict | None = None
        self.held: dict[str, float] = {}
        self.started_at = 0
        self.received: list[dict] = []
        self.drop_steps = False  # simulate a hung game: time.step is never answered
        self.late_last_frame_s = 0.0  # present a step's last frame this long after the step's reply
        self.die_event = False  # Godhome sends no hero_died (the fatal hit only); True: also send one
        self.scene = "GG_Hornet_1"
        self.roles: list[str] = []
        self.player = None  # frame -> set of inputs a person presses (used while the input role is off)
        self._player_prev: set[str] = set()
        self.ring: RingWriter | None = None  # hello option frame_share (Windows only)
        self.offer_frames = True  # False: an older mod without frame_share
        self.conn: socket.socket | None = None
        self.lock = threading.RLock()
        self._closed = False
        threading.Thread(target=self._serve, daemon=True).start()
        threading.Thread(target=self._realtime, daemon=True).start()

    def _realtime(self) -> None:
        """In realtime mode the game runs on its own at 60 fps."""
        while not self._closed:
            time.sleep(1 / 60)
            with self.lock:
                if self.mode == "realtime" and self.conn is not None:
                    try:
                        self._frame()
                    except OSError:
                        pass

    # ---- wire ----
    def _send(self, msg: dict) -> None:
        msg = {"frame": self.frame, "qpc": time.perf_counter(), "ut": 0.0, **msg}
        body = json.dumps(msg).encode()
        assert self.conn is not None
        self.conn.sendall(struct.pack("<i", len(body)) + body)

    def _recv(self) -> dict | None:
        assert self.conn is not None
        hdr = self.conn.recv(4, socket.MSG_WAITALL)
        if len(hdr) < 4:
            return None
        (n,) = struct.unpack("<i", hdr)
        return json.loads(self.conn.recv(n, socket.MSG_WAITALL))

    def _serve(self) -> None:
        while True:
            try:
                self.conn, _ = self.srv.accept()
            except OSError:
                return
            try:
                while (m := self._recv()) is not None:
                    self.received.append(m)
                    with self.lock:
                        self._handle(m)
            except OSError:
                pass

    def _reply(self, m: dict, msg: dict) -> None:
        self._send({**msg, "re": m["id"]})

    def _handle(self, m: dict) -> None:
        t = m["type"]
        if t == "ping":
            self._reply(m, {"type": "pong"})
        elif t == "hello":
            on = bool((m.get("options") or {}).get("frame_marker"))
            self.capture.marker = on
            marker = {"cell": MARKER.cell, "bits": MARKER.bits} if on else None
            self.roles = list(m["roles"])
            share = (m.get("options") or {}).get("frame_share")
            if self.ring is not None:
                self.ring.close()
                self.ring = None
            if share is not None and self.offer_frames:
                h, w = share.get("size") or (72, 128)
                self.ring = RingWriter(w, h)
            info = self.ring.info(readback=share.get("readback", "sync")) if self.ring is not None else None
            self._reply(
                m,
                {
                    "type": "hello",
                    "roles": m["roles"],
                    "game_version": "fake",
                    "frame_marker": marker,
                    "frame_share": info,
                },
            )
        elif t == "query":
            self._reply(m, {"type": "query", "scene": "GG_Workshop"})
        elif t == "signals.subscribe":
            self._reply(m, {"type": "signals.subscribed", "every": 1})
        elif t == "reset.boss":
            if self.mode == "step_locked":
                self._reply(m, {"type": "error", "reason": "reset needs frames to run"})
                return
            self.hero_hp, self.boss_hp, self.held, self.timeline = 9, self.boss_hp0, {}, []
            for _ in range(3):
                self._frame()
            self._reply(m, {"type": "reset.ready", "bosses": [{"id": 7, "name": "Hornet Boss 1", "hp": self.boss_hp}]})
        elif t == "time.mode":
            self.mode = m["mode"]
            if self.mode == "step_locked":
                self._reply(m, {"type": "time.stepped", "reached": self.frame})
            else:
                self._frame()
                self._reply(m, {"type": "time.mode"})
        elif t.startswith("input.") and "input" not in self.roles:
            self._reply(m, {"type": "error", "reason": "role 'input' is not enabled"})
        elif t == "input.timeline":
            self.pending = m
        elif t == "input.release_all":
            self.held, self.timeline = {}, []
            self._reply(m, {"type": "input.ack", "status": "consumed"})
        elif t == "time.step":
            if self.drop_steps:
                return
            for i in range(m["frames"]):
                last = i == m["frames"] - 1
                self._frame(present=not (last and self.late_last_frame_s > 0))
            self._reply(m, {"type": "time.stepped", "reached": self.frame})
            if self.late_last_frame_s > 0:  # capture delivers the step's last frame after the reply
                threading.Timer(self.late_last_frame_s, self._present, (self.frame,)).start()
        elif t in ("time.pause", "time.resume"):
            self._reply(m, {"type": t + "d"})
        elif t == "bye":
            pass
        else:
            self._reply(m, {"type": "error", "reason": f"fake: unknown {t}"})

    # ---- simulation ----
    def _start_pending(self) -> None:
        if self.pending is None:
            return
        m, self.pending = self.pending, None
        self.held, self.timeline, self.started_at = {}, sorted(m["events"], key=lambda e: e["at"]), self.frame + 1
        self._send({"type": "input.ack", "status": "consumed", "re": m["id"], "frame": self.frame + 1})

    def _frame(self, present: bool = True) -> None:
        self._start_pending()
        self.frame += 1
        elapsed = (self.frame - self.started_at) / 60
        while self.timeline and self.timeline[0]["at"] <= elapsed + 1e-6:
            e = self.timeline.pop(0)
            was = self.held.get(e["input"], 0.0)
            self.held[e["input"]] = e["value"]
            if e["input"] == "attack" and e["value"] > 0 and was == 0 and self.boss_hp > 0:
                self.boss_hp = max(0, self.boss_hp - 100)
                self._send({"type": "event", "name": "enemy_hit", "id": 7, "damage": 100, "hp": self.boss_hp})
                if self.boss_hp == 0:
                    self._send({"type": "event", "name": "enemy_died", "id": 7})
        if "input" in self.roles:
            pressed = {k for k, v in self.held.items() if v > 0}
        else:  # a person plays: their presses reach the game directly
            pressed = set(self.player(self.frame)) if self.player is not None else set()
            if "attack" in pressed and "attack" not in self._player_prev and self.boss_hp > 0:
                self.boss_hp = max(0, self.boss_hp - 100)
                self._send({"type": "event", "name": "enemy_hit", "id": 7, "damage": 100, "hp": self.boss_hp})
                if self.boss_hp == 0:
                    self._send({"type": "event", "name": "enemy_died", "id": 7})
            self._player_prev = pressed
        if self.frame % self.hurt_every == 0 and self.hero_hp > 0:
            self.hero_hp -= 1
            self._send({"type": "event", "name": "hero_damaged", "amount": 1, "hp": self.hero_hp, "hp_blue": 0})
            if self.hero_hp == 0 and self.die_event:
                self._send({"type": "event", "name": "hero_died"})
        hero = {"hp": self.hero_hp, "hp_max": 9, "hp_blue": 0, "mp": 0, "mp_reserve": 0, "x": 1.0, "y": 2.0}
        enemies = [{"id": 7, "name": "Hornet Boss 1", "hp": self.boss_hp, "x": 0, "y": 0}] if self.boss_hp > 0 else []
        self._send(
            {
                "type": "signals",
                "time": self.frame / 60,
                "scene": self.scene,
                "hero": hero,
                "enemies": enemies,
                "input": sorted(pressed),
            }
        )
        if present:
            self._present(self.frame)

    def _present(self, frame_no: int) -> None:
        self.capture.present(frame_no)
        if self.ring is not None:
            px = np.full((self.ring.h, self.ring.w, 4), frame_no % 256, dtype=np.uint8)
            self.ring.write(frame_no, px, time.perf_counter())

    def close(self) -> None:
        self._closed = True
        if self.ring is not None:
            self.ring.close()
        self.srv.close()
        if self.conn is not None:
            self.conn.close()
