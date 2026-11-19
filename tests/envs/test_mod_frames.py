"""ModFrameSource against a Python writer of the mod's frame ring (tests/envs/fake_game.py RingWriter)."""

import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="named shared memory and events are Windows only")

if sys.platform == "win32":
    from hollow_knight_rl_plus.envs.hk.capture import FrameTimeout
    from hollow_knight_rl_plus.envs.hk.mod_frames import SLOT_HEADER, ModFrameSource
    from tests.envs.fake_game import RingWriter


@pytest.fixture
def ring():
    r = RingWriter()
    yield r
    r.close()


def rgba(r, g, b, a=255, w=8, h=4):
    px = np.empty((h, w, 4), np.uint8)
    px[...] = (r, g, b, a)
    return px


def test_frames_arrive_in_bgra_with_their_game_frame(ring):
    src = ModFrameSource(0, ring.info())
    src.open()
    try:
        ring.write(41, rgba(10, 20, 30))
        f = src.next_after(0, timeout=2.0)
        assert f.game_frame == 41
        assert f.pixels.shape == (4, 8, 4)
        assert tuple(f.pixels[0, 0]) == (30, 20, 10, 255)  # BGRA, like WGC frames
        ring.write(42, rgba(1, 2, 3))
        g = src.next_after(f.index, timeout=2.0)
        assert (g.game_frame, g.index) == (42, f.index + 1)
        assert src.latest() is g
        for n in range(43, 43 + ring.slots):  # wrap around to f's slot
            ring.write(n, rgba(0, 0, 0))
        assert tuple(f.pixels[0, 0]) == (30, 20, 10, 255)  # frames are copies, not views of the ring
    finally:
        src.close()


def test_the_newest_of_several_writes_is_read(ring):
    src = ModFrameSource(0, ring.info())
    src.open()
    try:
        for n in range(1, 6):  # more writes than slots
            ring.write(n, rgba(n, n, n))
        f = src.next_after(0, timeout=2.0)
        while f.game_frame != 5:
            f = src.next_after(f.index, timeout=2.0)
        assert tuple(f.pixels[0, 0, :3]) == (5, 5, 5)
    finally:
        src.close()


def test_no_frame_times_out(ring):
    src = ModFrameSource(0, ring.info())
    src.open()
    try:
        with pytest.raises(FrameTimeout):
            src.next_after(0, timeout=0.1)
    finally:
        src.close()
    with pytest.raises(FrameTimeout):
        src.next_after(0, timeout=0.1)  # closed


def test_a_header_mismatch_is_refused(ring):
    src = ModFrameSource(0, ring.info(width=16, slot_bytes=SLOT_HEADER + 16 * 4 * 4))
    with pytest.raises(OSError, match="unexpected header"):
        src.open()
    src.close()
