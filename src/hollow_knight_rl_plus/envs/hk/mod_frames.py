"""Observations from the helper mod (protocol 0.3.0 ``frame_share``): the game's finished frame, shrunk on the GPU,
read from a named shared-memory ring. A frame source like ``WgcFrameSource`` (same methods), whose frames also
carry the game frame they show, so no frame marker is needed.

The mod writes a slot, then the ring's latest sequence number, then sets a named event; a reader thread waits on
the event and copies the newest slot (checking that it was not rewritten meanwhile).
"""

from __future__ import annotations

import ctypes
import mmap
import struct
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .capture import FrameTimeout

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32.OpenEventW.restype = ctypes.c_void_p
_kernel32.OpenEventW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
_kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
SYNCHRONIZE = 0x00100000
MAGIC = 0x52464B48
HEADER, SLOT_HEADER = 64, 32


@dataclass(frozen=True)
class ModFrame:
    index: int  # increasing per delivered frame
    t_capture: float  # end of the game frame (mod's QPC, perf_counter clock)
    t_arrival: float  # when Python had the copy
    pixels: np.ndarray  # H x W x 4, BGRA (like WGC frames), owned copy
    game_frame: int  # Time.frameCount of the frame shown
    t_written: float = 0.0  # when the mod finished writing it


class ModFrameSource:
    def __init__(self, hwnd: int, info: Mapping[str, Any]):
        self.hwnd = hwnd
        self.info = dict(info)
        self.w, self.h, self.slots = int(info["width"]), int(info["height"]), int(info["slots"])
        self.slot_bytes = int(info["slot_bytes"])
        self._cv = threading.Condition()
        self._latest: ModFrame | None = None
        self._index = 0
        self._closed = False
        self._mm: mmap.mmap | None = None
        self._event = None
        self._thread: threading.Thread | None = None
        self.arrivals: list[tuple[float, float]] = []
        self.record_arrivals = False
        self.torn = 0

    def open(self) -> None:
        self._mm = mmap.mmap(-1, int(self.info["bytes"]), tagname=str(self.info["name"]), access=mmap.ACCESS_READ)
        magic, _version, w, h, c, slots = struct.unpack_from("<6I", self._mm, 0)
        if magic != MAGIC or (w, h, c, slots) != (self.w, self.h, 4, self.slots):
            raise OSError(f"frame ring {self.info['name']} has an unexpected header {magic:#x} {w}x{h}x{c} {slots}")
        self._event = _kernel32.OpenEventW(SYNCHRONIZE, 0, str(self.info["event"]))
        if not self._event:
            raise OSError(f"cannot open event {self.info['event']} ({ctypes.get_last_error()})")
        self._thread = threading.Thread(target=self._run, name="mod-frames", daemon=True)
        self._thread.start()

    def _read(self, seen: int) -> tuple[int, ModFrame | None]:
        """The newest slot if newer than ``seen``, with its sequence number (``seen`` when there is none)."""
        mm = self._mm
        assert mm is not None
        for _ in range(3):
            (seq,) = struct.unpack_from("<q", mm, 32)
            if seq <= seen:
                return seen, None
            off = HEADER + (seq % self.slots) * self.slot_bytes
            s0, frame, qpc_end, qpc_written = struct.unpack_from("<qqdd", mm, off)
            if s0 != seq:
                self.torn += 1
                continue
            px = np.frombuffer(mm, np.uint8, self.w * self.h * 4, off + SLOT_HEADER).reshape(self.h, self.w, 4)
            pixels = cv2.cvtColor(px, cv2.COLOR_RGBA2BGRA)  # a copy, in BGRA like WGC frames
            (s1,) = struct.unpack_from("<q", mm, off)
            if s1 != seq:
                self.torn += 1
                continue
            t = time.perf_counter()
            self._index += 1
            return seq, ModFrame(self._index, qpc_end, t, pixels, int(frame), qpc_written)
        return seen, None

    def _run(self) -> None:
        seen = 0
        while not self._closed:
            _kernel32.WaitForSingleObject(self._event, 50)
            if self._closed:
                break
            seen, f = self._read(seen)  # the slot's own number: a frame written meanwhile is read next round
            if f is None:
                continue
            with self._cv:
                self._latest = f
                if self.record_arrivals:
                    self.arrivals.append((f.t_capture, f.t_arrival))
                self._cv.notify_all()

    # ---- the frame-source interface (as WgcFrameSource) -------------------------------------------------

    def latest(self) -> ModFrame | None:
        with self._cv:
            return self._latest

    def next_after(self, prev_index: int, t_min: float = 0.0, timeout: float = 1.0) -> ModFrame:
        deadline = time.perf_counter() + timeout
        with self._cv:
            while True:
                f = self._latest
                if f is not None and f.index > prev_index and f.t_arrival >= t_min:
                    return f
                if self._closed:
                    raise FrameTimeout("mod frame source closed")
                left = deadline - time.perf_counter()
                if left <= 0:
                    raise FrameTimeout(f"no mod frame after #{prev_index} with t >= {t_min:.4f} within {timeout}s")
                self._cv.wait(left)

    def settled(self, prev_index: int, quiet_s: float, timeout: float = 1.0) -> ModFrame:
        return self.next_after(prev_index, timeout=timeout)  # step-locked: the mod shares only a step's last frame

    def minimised(self) -> bool:
        return bool(_user32.IsIconic(self.hwnd))

    def close(self) -> None:
        self._closed = True
        with self._cv:
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._event:
            _kernel32.CloseHandle(self._event)
            self._event = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
