"""Lossless video for image keys in episode files (spec 03 §4): H.264 with ``-qp 0``, decoded back bit-exact.

Grayscale frames (``[T, 1, H, W]``) use ``libx264`` in ``gray``; RGB frames (``[T, 3, H, W]``) use ``libx264rgb``.
Consecutive game frames share most pixels, so this stores about 2.6x smaller than raw for 160x90 grayscale and about
3x for 640x360 RGB (M2 measurements); every player opens the files. ffmpeg comes from ``imageio-ffmpeg``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

FPS = 15  # nominal: only players use it; records keep their own timing
_FORMATS = {1: ("gray", ["-c:v", "libx264", "-pix_fmt", "gray"]), 3: ("rgb24", ["-c:v", "libx264rgb"])}


def supported(x: torch.Tensor) -> bool:
    """Whether ``x`` (``[T, C, H, W]``) can be stored as video: uint8 with 1 or 3 channels."""
    return x.dtype == torch.uint8 and x.ndim == 4 and x.shape[1] in _FORMATS


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def encode(x: torch.Tensor, path: str | Path) -> None:
    """Write ``x`` (``[T, C, H, W]`` uint8, C in 1 or 3) to ``path`` (``.mkv``) losslessly."""
    if not supported(x):
        raise ValueError(f"video needs uint8 [T, 1|3, H, W], got {x.dtype} {tuple(x.shape)}")
    _t, c, h, w = x.shape
    pix, codec = _FORMATS[c]
    frames = x.permute(0, 2, 3, 1).contiguous().numpy()
    cmd = [_ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", str(FPS)]
    cmd += ["-i", "-", *codec, "-qp", "0", "-preset", "medium", str(path)]
    subprocess.run(cmd, input=frames.tobytes(), check=True, capture_output=True)


def decode(path: str | Path, shape: tuple[int, ...]) -> torch.Tensor:
    """Read a video written by ``encode`` back as ``shape`` (``[T, C, H, W]`` uint8), bit-exact."""
    t, c, h, w = shape
    pix = _FORMATS[c][0]
    cmd = [_ffmpeg(), "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", pix, "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    if len(raw) != t * c * h * w:
        raise ValueError(f"{path}: decoded {len(raw)} bytes, expected {t * c * h * w} for shape {tuple(shape)}")
    return torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(t, h, w, c).copy()).permute(0, 3, 1, 2).contiguous()
