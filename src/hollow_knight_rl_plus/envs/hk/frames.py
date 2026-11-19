"""Where ``HKEnv`` gets its frames (``env.frames``, 02 §5): a part that says what to ask the helper mod for and
opens the ``FrameSource`` once the game window and the mod's hello are known.

    env/frames=mod   # conf/env/frames/mod.yaml: ModFrames, the env=hk default
    env/frames=wgc   # conf/env/frames/wgc.yaml: WgcFrames, screen capture of the game window

A new source implements the same members: ``exact``, ``marker``, ``needs_visible``, ``mod_options(obs)`` and
``open(hwnd, hello)``. Comparison of the two: docs/results/2026-11-18-frame-source.md.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol

log = logging.getLogger(__name__)


class HKFrames(Protocol):
    #: every frame carries the game frame it shows (no frame marker, no timing heuristic needed)
    exact: bool
    #: whether the mod should draw the frame marker into each frame (02 §5, 08 §4.4)
    marker: bool
    #: whether frames stop while the window is minimised (a reset then restores the window first)
    needs_visible: bool

    def mod_options(self, obs: Any) -> dict:
        """Hello options for the mod (merged into ``mod_options``)."""
        ...

    def open(self, hwnd: int, hello: dict) -> Any:
        """The opened ``FrameSource`` for the game window, given the mod's hello reply."""
        ...


class ModFrames:
    """Frames shared by the helper mod (protocol 0.3.0 ``frame_share``): at the end of each frame the mod copies
    the finished image, shrinks it on the GPU to ``size`` ([H, W]; None = the full window) and writes it into
    shared memory with its frame number. ``readback``: ``sync`` (read at once, frames 1-4 ms old) or ``async``
    (one frame older in realtime). ``flip_y``: only for a graphics API whose screen grab is bottom-up. With an
    observation crop the mod shares full-size frames, so the crop is not cut from an already shrunk image."""

    exact = True
    marker = False
    needs_visible = False  # the mod keeps rendering minimised: the game may stay minimised all run

    def __init__(self, size: Sequence[int] | None = None, readback: str = "sync", flip_y: bool | None = None):
        if readback not in ("sync", "async"):
            raise ValueError(f"ModFrames: unknown readback {readback!r} (sync | async)")
        self.size = None if size is None else [int(v) for v in size]
        self.readback, self.flip_y = readback, flip_y

    def mod_options(self, obs: Any) -> dict:
        size = self.size
        if size is not None and getattr(obs, "crop", None) is not None:
            log.info("observation crop set: the mod shares full-size frames (frames.size ignored)")
            size = None
        share: dict = {"size": size, "readback": self.readback}
        if self.flip_y is not None:
            share["flip_y"] = bool(self.flip_y)
        return {"frame_share": share}

    def open(self, hwnd: int, hello: dict) -> Any:
        from .env import EnvFault
        from .mod_frames import ModFrameSource

        info = hello.get("frame_share")
        if not info:
            raise EnvFault("frames: ModFrames, but the helper mod did not offer frame_share (protocol 0.3.0)")
        source = ModFrameSource(hwnd, info)
        source.open()
        return source


class WgcFrames:
    """Windows.Graphics.Capture of the game window (the M0 choice). ``marker``: the mod draws the frame counter
    into each frame so every observation is matched to its exact game frame (read and blanked before the
    observation pipeline); without it the env falls back to a timing heuristic. Gets no frames while the window
    is minimised."""

    exact = False
    needs_visible = True

    def __init__(self, marker: bool = True) -> None:
        self.marker = bool(marker)

    def mod_options(self, obs: Any) -> dict:
        return {}

    def open(self, hwnd: int, hello: dict) -> Any:
        from .capture import WgcFrameSource

        source = WgcFrameSource(hwnd)
        source.open()
        return source
