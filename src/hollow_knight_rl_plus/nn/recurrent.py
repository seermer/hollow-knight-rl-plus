"""Recurrent cores (spec 04 §1.1). Plain modules: ``forward(x, *state) -> (y, *new_state)``.

A core declares ``state_shapes`` ({name: shape per sample}); the model keys them as ``state/<module>/<name>`` (read)
and ``next_state/<module>/<name>`` (written), and the actor carries them between steps.
"""

from __future__ import annotations

from torch import Tensor, nn


class GRUCore(nn.Module):
    """A lazy linear projection to ``hidden`` units, then a GRU cell:
    ``(x [N, F], h [N, hidden]) -> (y [N, hidden], h' [N, hidden])`` with ``y = h'``."""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.hidden = hidden
        self.state_shapes = {"h": (hidden,)}
        self.inp = nn.Sequential(nn.LazyLinear(hidden), nn.ReLU())
        self.cell = nn.GRUCell(hidden, hidden)

    def forward(self, x: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        h2 = self.cell(self.inp(x), h.to(x.dtype))
        return h2, h2
