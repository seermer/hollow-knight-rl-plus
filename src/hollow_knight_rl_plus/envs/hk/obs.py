"""Observations from the helper mod (spec 02 §5, protocol 0.4.0 ``frame_share``).

The mod prepares every frame on the GPU, in this order: crop to a box, resize, gray or RGB, then pad
(docs/results/2026-11-19-mod-frame-prep.md). ``ModObs`` holds those settings, tells the mod (``frame_share``) and
turns each shared frame into ``obs/pixels: uint8 [C, H, W]``, filling ``masks`` first.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from ...core.specs import Composite, Meta, Unbounded


class ModObs:
    """What the mod shares as the observation, and the regions Python blanks.

    - ``color``: ``gray`` (1 channel) or ``rgb`` (3).
    - ``crop``: ``[x, y, w, h]`` in screen pixels from the top-left corner (default: the whole screen).
    - ``size``: ``[height, width]`` to resize to (default: the crop's size).
    - ``pad``: ``[height, width]`` to pad to, the image centred, with ``pad_value``.
    - ``masks``: boxes ``[x0, y0, x1, y1]`` as fractions of the image before padding, filled with ``fill``
      (e.g. HUD regions the policy should not see).

    ``bind(screen)`` (the game's ``[height, width]``) fixes the observation's shape; ``HKEnv`` calls it.
    ``frame_shape`` is ``(channels, height, width)`` of the frames the mod must share; ``HKEnv`` checks it at
    connection. A part that reshapes frames in Python keeps ``frame_shape`` and sets its own ``spec``.
    """

    def __init__(
        self,
        color: str = "gray",
        crop: Sequence[int] | None = None,
        size: Sequence[int] | None = None,
        pad: Sequence[int] | None = None,
        pad_value: int = 0,
        masks: Sequence[Sequence[float]] = (),
        fill: int = 0,
    ) -> None:
        if color not in ("gray", "rgb"):
            raise ValueError(f"color is gray or rgb, not {color!r}")
        for name, v, n in (("crop", crop, 4), ("size", size, 2), ("pad", pad, 2)):
            if v is not None and len(v) != n:
                raise ValueError(f"{name} needs {n} integers, got {list(v)}")
        self.color = color
        self.crop = None if crop is None else [int(v) for v in crop]
        self.size = None if size is None else [int(v) for v in size]
        self.pad = None if pad is None else [int(v) for v in pad]
        self.pad_value, self.fill = int(pad_value), int(fill)
        self.masks = [self._box(m) for m in masks]
        self.spec = Composite()
        self.frame_shape: tuple[int, int, int] = (0, 0, 0)
        self._image: tuple[int, int] = (0, 0)  # height, width before padding
        self._offset: tuple[int, int] = (0, 0)  # where the image sits inside the padding

    @staticmethod
    def _box(b: Sequence[float]) -> tuple[float, float, float, float]:
        if len(b) != 4 or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
            raise ValueError(f"mask {list(b)} must be [x0, y0, x1, y1] fractions with x0 < x1, y0 < y1")
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

    @property
    def channels(self) -> int:
        return 1 if self.color == "gray" else 3

    def bind(self, screen: Sequence[int]) -> None:
        """The observation's shape for a game screen of ``[height, width]`` pixels."""
        h, w = self.size or ((self.crop[3], self.crop[2]) if self.crop else (int(screen[0]), int(screen[1])))
        ph, pw = self.pad or (h, w)
        if ph < h or pw < w:
            raise ValueError(f"pad {[ph, pw]} is smaller than the image {[h, w]}")
        self._image, self._offset = (h, w), ((ph - h) // 2, (pw - w) // 2)
        self.frame_shape = (self.channels, ph, pw)
        self.spec = Composite(pixels=Unbounded((self.channels, ph, pw), torch.uint8, meta=Meta(provenance="pixel")))

    @property
    def frame_share(self) -> dict[str, Any]:
        """The hello option that makes the mod share frames prepared this way."""
        return {"color": self.color, "crop": self.crop, "size": self.size, "pad": self.pad, "pad_value": self.pad_value}

    def __call__(self, pixels: np.ndarray) -> torch.Tensor:
        """``pixels``: the mod's frame, ``H x W`` (gray) or ``H x W x 3`` (RGB), owned by the caller."""
        if self.masks:
            (h, w), (oy, ox) = self._image, self._offset
            for x0, y0, x1, y1 in self.masks:
                pixels[oy + round(y0 * h) : oy + round(y1 * h), ox + round(x0 * w) : ox + round(x1 * w)] = self.fill
        x = torch.from_numpy(pixels)
        return x[None] if x.ndim == 2 else x.permute(2, 0, 1).contiguous()
