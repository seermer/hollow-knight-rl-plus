"""A fake Hollow Knight for env tests: a loopback server speaking the helper-mod protocol with step-locked
semantics, sharing frames through the mod's shared-memory ring (Windows only).

Dynamics: a tapped ``attack`` costs the boss 100 HP (an ``enemy_hit`` event), the boss dies at 0 (an
``enemy_died`` event); the hero loses one mask every ``hurt_every`` frames and dies at 0. Frames have the shape the
hello's ``frame_share`` asks for on a ``SCREEN`` sized game; the image holds the game frame number (mod 256), the
padding ``pad_value``.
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

SCREEN = (72, 128)  # the fake game's screen, [height, width]
HEADER, SLOT_HEADER, MAGIC = 64, 32, 0x52464B48  # the frame ring (mods/HKRLBridge/src/FrameShare.cs)

if sys.platform == "win32":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateEventW.restype = ctypes.c_void_p
    _k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
    _k32.SetEvent.argtypes = [ctypes.c_void_p]
    _k32.CloseHandle.argtypes = [ctypes.c_void_p]

_names = itertools.count()


class RingWriter:
    """What the mod writes: header, slots of {seq, frame, qpc_end, qpc_written, pixels}, then the event."""

    def __init__(self, w=8, h=4, c=1, slots=3):
        self.w, self.h, self.c, self.slots = w, h, c, slots
        self.slot_bytes = SLOT_HEADER + w * h * c
        self.name = f"Local\\hkrl_test_{os.getpid()}_{next(_names)}"
        self.bytes = HEADER + slots * self.slot_bytes
        self.mm = mmap.mmap(-1, self.bytes, tagname=self.name)
        struct.pack_into("<6IQq", self.mm, 0, MAGIC, 2, w, h, c, slots, self.slot_bytes, 0)
        self.event = _k32.CreateEventW(None, 0, 0, self.name + "_evt")
        self.seq = 0

    def info(self, **over):
        d = {
            "name": self.name,
            "event": self.name + "_evt",
            "width": self.w,
            "height": self.h,
            "channels": self.c,
            "slots": self.slots,
            "slot_bytes": self.slot_bytes,
            "bytes": self.bytes,
            "screen": list(SCREEN),
        }
        d.update(over)
        return d

    def write(self, frame: int, px: np.ndarray, qpc: float = 1.0) -> None:
        s = self.seq + 1
        off = HEADER + (s % self.slots) * self.slot_bytes
        struct.pack_into("<q", self.mm, off, -1)
        self.mm[off + SLOT_HEADER : off + self.slot_bytes] = np.ascontiguousarray(px, np.uint8).tobytes()
        struct.pack_into("<qdd", self.mm, off + 8, frame, qpc, qpc + 0.001)
        struct.pack_into("<q", self.mm, off, s)
        struct.pack_into("<q", self.mm, 32, s)
        self.seq = s
        _k32.SetEvent(self.event)

    def close(self):
        _k32.CloseHandle(self.event)
        self.mm.close()


class FakeFrames:
    """What the mod's frame_share makes of a frame: the hello options decide the shape (crop, size, pad, color)."""

    def __init__(self, share: dict) -> None:
        crop, size, pad = share.get("crop"), share.get("size"), share.get("pad")
        self.image = tuple(size) if size else ((crop[3], crop[2]) if crop else SCREEN)
        self.out = tuple(pad) if pad else self.image
        self.c = 1 if share.get("color", "rgb") == "gray" else 3
        self.pad_value = int(share.get("pad_value") or 0)
        self.ring = RingWriter(self.out[1], self.out[0], self.c)

    def present(self, frame_no: int) -> None:
        (h, w), (oh, ow) = self.image, self.out
        px = np.full((oh, ow, self.c), self.pad_value, dtype=np.uint8)
        y, x = (oh - h) // 2, (ow - w) // 2
        px[y : y + h, x : x + w] = frame_no % 256
        self.ring.write(frame_no, px, time.perf_counter())


class FakeGame:
    def __init__(self, hurt_every: int = 10_000, boss_hp: int = 900) -> None:
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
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
        self.late_last_frame_s = 0.0  # share a step's last frame this long after the step's reply
        self.die_event = False  # Godhome sends no hero_died (the fatal hit only); True: also send one
        self.scene = "GG_Hornet_1"
        self.roles: list[str] = []
        self.player = None  # frame -> set of inputs a person presses (used while the input role is off)
        self._player_prev: set[str] = set()
        self.frames: FakeFrames | None = None  # from the hello option frame_share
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
            self.roles = list(m["roles"])
            share = (m.get("options") or {}).get("frame_share")
            if self.frames is not None:
                self.frames.ring.close()
            self.frames = FakeFrames(share) if share is not None else None
            info = self.frames.ring.info() if self.frames is not None else None
            self._reply(m, {"type": "hello", "roles": m["roles"], "game_version": "fake", "frame_share": info})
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
            if self.late_last_frame_s > 0:  # the step's last frame is shared after the reply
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
        if self.frames is not None:
            self.frames.present(frame_no)

    def close(self) -> None:
        self._closed = True
        if self.frames is not None:
            self.frames.ring.close()
        self.srv.close()
        if self.conn is not None:
            self.conn.close()
