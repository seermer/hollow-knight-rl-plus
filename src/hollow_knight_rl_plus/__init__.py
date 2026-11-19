"""Plug-and-play RL framework for Hollow Knight boss fights from pixels.

This import stays cheap and platform-neutral (spec 09 §1).
"""

import os

# PyTorch's OpenMP threads otherwise spin between small parallel ops: an env stepping every few ms with pixel tensors
# over 32k elements (320x180 and up) kept ~7 cores busy doing nothing (docs/results/2026-11-18-frame-source.md).
# Passive waiting removes that at no measured cost to large ops. Takes effect only if torch is not imported yet;
# set OMP_WAIT_POLICY yourself to choose otherwise.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

__version__ = "0.1.0"
