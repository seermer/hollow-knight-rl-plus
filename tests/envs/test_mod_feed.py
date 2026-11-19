"""ModFeed: signal snapshots aligned to frames."""

import pytest

from hollow_knight_rl_plus.envs.hk.mod import ModError
from hollow_knight_rl_plus.envs.hk.parts import ModFeed


class _Sub:
    def __init__(self, items):
        self.items = list(items)

    def drain(self):
        out, self.items = self.items, []
        return out


class _Mod:
    def __init__(self, frames):
        self.frames = frames

    def subscribe(self, kind, maxlen):
        return _Sub([{"frame": f} for f in self.frames] if kind == "signals" else [])


def test_a_frame_needs_its_own_snapshot():
    """Pixels and signals are one frame, in step-locked and realtime alike: a later snapshot is a fault."""
    feed = ModFeed(_Mod([99, 101]))
    with pytest.raises(ModError, match="frame 100"):
        feed.at_frame(100, timeout=0.0)
    assert feed.at_frame(101, timeout=0.0)["frame"] == 101
