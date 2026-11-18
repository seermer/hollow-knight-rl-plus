"""Pixel HUD reading: the hero's health masks, from captured frames only (vanilla signal source, 02 §5.1).

The masks sit in a row at the top left of the HUD. ``MaskCounter.calibrate`` finds them in a frame taken at full
health (bright blobs in the HUD band), then ``count`` reads how many are filled. Positions are found, not
hard-coded, so the counter follows resolution and HUD scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# HUD band searched for masks, as fractions of the client area (top-left corner of the screen).
BAND_Y = (0.04, 0.16)
BAND_X = (0.10, 0.55)


def _gray(frame: np.ndarray) -> np.ndarray:
    """BGRA or BGR uint8 -> float32 luminance."""
    f = frame[..., :3].astype(np.float32)
    return 0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]


@dataclass
class MaskCounter:
    centers: list[tuple[int, int]]  # (x, y) of each mask, left to right
    radius: int
    threshold: float  # mean brightness above which a mask counts as filled

    @classmethod
    def calibrate(cls, frame: np.ndarray, expected: int | None = None, bright: float = 200.0) -> MaskCounter:
        """Locate the masks in a frame showing ``expected`` filled masks (full health).

        Masks are bright blobs of similar size on one row with regular spacing. The first mask can touch the soul
        vessel's highlight and merge with it, so the regular row is extended to the left while the next position
        is still bright.
        """
        import cv2

        g = _gray(frame)
        h, w = g.shape
        y0, y1 = int(BAND_Y[0] * h), int(BAND_Y[1] * h)
        x0, x1 = int(BAND_X[0] * w), int(BAND_X[1] * w)
        band = (g[y0:y1, x0:x1] > bright).astype(np.uint8)
        n, _, stats, cents = cv2.connectedComponentsWithStats(band, connectivity=8)
        size = 17.0 * h / 720.0  # mask width at 720p, the scale reference
        blobs = [
            (x0 + cents[i][0], y0 + cents[i][1])
            for i in range(1, n)
            if 0.6 * size <= stats[i, cv2.CC_STAT_WIDTH] <= 1.5 * size
            and 0.6 * size <= stats[i, cv2.CC_STAT_HEIGHT] <= 1.8 * size
        ]
        if not blobs:
            raise ValueError("no mask-like blobs in the HUD band; is the HUD visible?")
        # the largest group on one row
        tol = 0.012 * h
        row = max(([b for b in blobs if abs(b[1] - a[1]) <= tol] for a in blobs), key=len)
        row.sort()
        if len(row) < 2:
            raise ValueError("fewer than two masks found; cannot infer spacing")
        dx = float(np.median(np.diff([b[0] for b in row])))
        y = float(np.median([b[1] for b in row]))
        xs = [row[0][0]]
        for b in row[1:]:  # keep the regular chain from the left
            if abs(b[0] - xs[-1] - dx) > 0.25 * dx:
                break
            xs.append(b[0])
        radius = max(2, int(size * 0.25))
        filled_level = float(np.median([cls._mean(g, (int(x), int(y)), radius) for x in xs]))
        while xs[0] - dx > 0 and cls._mean(g, (int(xs[0] - dx), int(y)), radius) > 0.7 * filled_level:
            xs.insert(0, xs[0] - dx)
        centers = [(round(x), round(y)) for x in xs]
        if expected is not None and len(centers) != expected:
            raise ValueError(f"found {len(centers)} masks, expected {expected}")
        return cls(centers=centers, radius=radius, threshold=0.5 * filled_level)

    @staticmethod
    def _mean(g: np.ndarray, c: tuple[int, int], r: int) -> float:
        x, y = c
        return float(g[y - r : y + r + 1, x - r : x + r + 1].mean())

    def filled(self, frame: np.ndarray) -> list[bool]:
        g = _gray(frame)
        return [self._mean(g, c, self.radius) > self.threshold for c in self.centers]

    def count(self, frame: np.ndarray) -> int:
        """Filled masks counted from the left; the row is contiguous, so stop at the first empty one."""
        n = 0
        for f in self.filled(frame):
            if not f:
                break
            n += 1
        return n
