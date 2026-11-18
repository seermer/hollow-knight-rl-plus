"""Window capture with Windows.Graphics.Capture (WGC), which reads a window's own surface, so it works while
the window is covered by other windows (not while minimised).

Frames carry the capture timestamp WGC reports (SystemRelativeTime, QPC-based), converted to seconds on the
``time.perf_counter()`` clock, so they line up with helper-mod timestamps (``mod.py``).
"""

from __future__ import annotations

import contextlib
import ctypes
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass

import numpy as np

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_dwmapi = ctypes.WinDLL("dwmapi")


def ensure_dpi_aware() -> None:
    """Window geometry must be in physical pixels to match captured frames; a DPI-unaware process gets scaled
    coordinates on displays above 100% scale. Per-monitor v2; harmless if already set."""
    _user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


@dataclass(frozen=True)
class CapturedFrame:
    index: int  # increasing per delivered frame
    t_capture: float  # seconds, perf_counter clock
    t_arrival: float  # when Python received it
    pixels: np.ndarray  # H x W x 4, BGRA, owned copy


class FrameTimeout(TimeoutError):
    pass


@dataclass(frozen=True)
class FrameMarker:
    """The helper mod's frame counter drawn into the bottom-right corner (mods/HKRLBridge/src/FrameMarker.cs):
    a white and a black guard cell, then ``bits`` cells of ``frameCount mod 2**bits``, most significant first."""

    cell: int = 4
    bits: int = 16

    @property
    def width(self) -> int:
        return (self.bits + 2) * self.cell

    def read(self, pixels: np.ndarray) -> int | None:
        """The counter in a client-area frame (BGRA/BGR/gray), or None if the guards do not match."""
        h, w = pixels.shape[:2]
        if h < self.cell or w < self.width:
            return None
        y = h - self.cell // 2 - 1
        xs = w - self.width + self.cell // 2 + self.cell * np.arange(self.bits + 2)
        row = pixels[y, xs]
        lum = row[:, :3].mean(axis=1) if row.ndim == 2 else row.astype(np.float32)
        on = lum > 128
        if not on[0] or on[1] or np.any((lum > 64) & (lum < 192)):
            return None
        value = 0
        for b in on[2:]:
            value = (value << 1) | int(b)
        return value

    def blank(self, pixels: np.ndarray) -> None:
        """Paints the marker black in place, so observations do not contain it."""
        pixels[-self.cell :, -self.width :] = 0

    def unwrap(self, value: int, near: int) -> int:
        """The full frame number with these low bits that is closest to ``near``."""
        span = 1 << self.bits
        base = near - (near % span) + value
        return min((base - span, base, base + span), key=lambda f: abs(f - near))


class WgcFrameSource:
    """Delivers frames of one window. ``next_after`` implements the eligibility rule of 02 §2.1."""

    def __init__(self, hwnd: int, *, min_interval_ms: int | None = None, client_only: bool = True):
        self.hwnd = hwnd
        self.min_interval_ms = min_interval_ms
        self.client_only = client_only
        self._box_for: tuple[int, int] | None = None
        self._box = (0, 0, 1, 1)
        self._cv = threading.Condition()
        self._latest: CapturedFrame | None = None
        self._index = 0
        self._control = None
        self._closed = False
        self.arrivals: list[tuple[float, float]] = []  # (t_capture, t_arrival), for latency measurements
        self.record_arrivals = False

    def open(self) -> None:
        from windows_capture import WindowsCapture

        ensure_dpi_aware()
        cap = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            minimum_update_interval=self.min_interval_ms,
            window_hwnd=self.hwnd,
        )

        @cap.event
        def on_frame_arrived(frame, control):
            t_arrival = time.perf_counter()
            t_capture = frame.timespan / 1e7
            buf = frame.frame_buffer
            if self.client_only:
                x, y, w, h = self._client_box(buf.shape[1], buf.shape[0])
                buf = buf[y : y + h, x : x + w]
            pixels = np.array(buf, copy=True)
            with self._cv:
                self._index += 1
                self._latest = CapturedFrame(self._index, t_capture, t_arrival, pixels)
                if self.record_arrivals:
                    self.arrivals.append((t_capture, t_arrival))
                self._cv.notify_all()

        @cap.event
        def on_closed():
            with self._cv:
                self._closed = True
                self._cv.notify_all()

        self._control = cap.start_free_threaded()

    def _client_box(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Client area inside a captured window frame. WGC captures the visible window bounds (title bar and
        borders included); the box is recomputed when the frame size changes."""
        if self._box_for != (frame_w, frame_h):
            bounds = wintypes.RECT()
            _dwmapi.DwmGetWindowAttribute(
                self.hwnd, 9, ctypes.byref(bounds), ctypes.sizeof(bounds)
            )  # EXTENDED_FRAME_BOUNDS
            client = wintypes.RECT()
            _user32.GetClientRect(self.hwnd, ctypes.byref(client))
            origin = wintypes.POINT(0, 0)
            _user32.ClientToScreen(self.hwnd, ctypes.byref(origin))
            x, y = origin.x - bounds.left, origin.y - bounds.top
            w, h = min(client.right, frame_w - x), min(client.bottom, frame_h - y)
            self._box = (max(0, x), max(0, y), max(1, w), max(1, h))
            self._box_for = (frame_w, frame_h)
        return self._box

    def latest(self) -> CapturedFrame | None:
        with self._cv:
            return self._latest

    def next_after(self, prev_index: int, t_min: float = 0.0, timeout: float = 1.0) -> CapturedFrame:
        """First frame with index > prev_index that reached Python at or after t_min (02 §2.1). Arrival, not
        WGC's own timestamp, is the capture time: M0 measured the WGC stamp about 5 ms after arrival."""
        deadline = time.perf_counter() + timeout
        with self._cv:
            while True:
                f = self._latest
                if f is not None and f.index > prev_index and f.t_arrival >= t_min:
                    return f
                if self._closed:
                    raise FrameTimeout("capture session closed")
                left = deadline - time.perf_counter()
                if left <= 0:
                    raise FrameTimeout(f"no frame after #{prev_index} with t >= {t_min:.4f} within {timeout}s")
                self._cv.wait(left)

    def settled(self, prev_index: int, quiet_s: float, timeout: float = 1.0) -> CapturedFrame:
        """The newest frame after prev_index once no newer one has arrived for ``quiet_s``. For a game that has
        stopped presenting (step-locked, held in its frame gate) this is the last frame it rendered: frames
        of a step reach Python in order, a few milliseconds after they are presented."""
        deadline = time.perf_counter() + timeout
        f = self.next_after(prev_index, timeout=timeout)
        while True:
            left = deadline - time.perf_counter()
            try:
                f = self.next_after(f.index, timeout=min(quiet_s, max(left, 0.0)))
            except FrameTimeout:
                if self._closed:
                    raise
                return f

    def minimised(self) -> bool:
        return bool(_user32.IsIconic(self.hwnd))

    def close(self) -> None:
        if self._control is not None:
            with contextlib.suppress(Exception):  # the window and its session may already be gone
                self._control.stop()
            self._control = None
