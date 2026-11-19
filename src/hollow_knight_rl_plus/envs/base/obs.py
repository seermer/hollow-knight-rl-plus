"""Native frame → policy observation (spec 02 §5). Stateless by contract."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from ...core.specs import Composite, Meta, Unbounded

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 as fractions of the frame


class PixelObs:
    """Crop → mask regions → grayscale or RGB → resize, giving ``obs/pixels: uint8 [C, H, W]``.

    - ``crop``: a box in fractions of the native frame (default: all of it).
    - ``masks``: boxes (fractions of the *cropped* frame) filled with ``fill``, e.g. HUD regions the policy
      should not see.
    - Input frames are BGRA or BGR (Windows capture) or single-channel.
    """

    def __init__(
        self,
        size: Sequence[int] = (90, 160),
        grayscale: bool = True,
        crop: Sequence[float] | None = None,
        masks: Sequence[Sequence[float]] = (),
        fill: int = 0,
    ) -> None:
        if len(size) != 2:
            raise ValueError("size is [height, width]")
        self.size = (int(size[0]), int(size[1]))
        self.grayscale = grayscale
        self.crop: Box | None = None if crop is None else self._box(crop)
        self.masks = [self._box(m) for m in masks]
        self.fill = fill
        self.spec = Composite(
            pixels=Unbounded((1 if grayscale else 3, *self.size), torch.uint8, meta=Meta(provenance="pixel"))
        )

    @staticmethod
    def _box(b: Sequence[float]) -> Box:
        if len(b) != 4 or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
            raise ValueError(f"box {list(b)} must be [x0, y0, x1, y1] fractions with x0 < x1, y0 < y1")
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

    @staticmethod
    def _cut(img: np.ndarray, box: Box) -> tuple[slice, slice]:
        h, w = img.shape[:2]
        return slice(round(box[1] * h), round(box[3] * h)), slice(round(box[0] * w), round(box[2] * w))

    def __call__(self, frame: np.ndarray) -> torch.Tensor:
        import cv2

        img = frame
        if self.crop is not None:
            img = img[self._cut(img, self.crop)]
        bgra = img.ndim == 3 and img.shape[2] == 4
        if self.grayscale:
            if img.ndim == 3:
                img = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGRA2GRAY if bgra else cv2.COLOR_BGR2GRAY)
        elif img.ndim == 3:
            img = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGRA2RGB if bgra else cv2.COLOR_BGR2RGB)
        else:
            raise ValueError("RGB observations need a colour frame")
        if self.masks:
            img = img.copy()
            for m in self.masks:
                img[self._cut(img, m)] = self.fill
        img = cv2.resize(img, (self.size[1], self.size[0]), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(np.ascontiguousarray(img))
        return x[None] if x.ndim == 2 else x.permute(2, 0, 1).contiguous()
