"""ModFrameSource against a Python writer of the mod's frame ring (tests/envs/fake_game.py RingWriter)."""

import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="named shared memory and events are Windows only")

if sys.platform == "win32":
    from hollow_knight_rl_plus.envs.hk.mod_frames import SLOT_HEADER, FrameTimeout, ModFrameSource
    from tests.envs.fake_game import RingWriter


@pytest.fixture
def ring():
    r = RingWriter(c=3)
    yield r
    r.close()


def rgb(r, g, b, w=8, h=4):
    px = np.empty((h, w, 3), np.uint8)
    px[...] = (r, g, b)
    return px


def test_frames_arrive_with_their_game_frame(ring):
    src = ModFrameSource(ring.info())
    src.open()
    try:
        ring.write(41, rgb(10, 20, 30))
        f = src.next_after(0, timeout=2.0)
        assert f.game_frame == 41
        assert f.pixels.shape == (4, 8, 3)
        assert tuple(f.pixels[0, 0]) == (10, 20, 30)  # RGB, as the mod writes it
        ring.write(42, rgb(1, 2, 3))
        g = src.next_after(f.index, timeout=2.0)
        assert (g.game_frame, g.index) == (42, f.index + 1)
        assert src.latest() is g
        for n in range(43, 43 + ring.slots):  # wrap around to f's slot
            ring.write(n, rgb(0, 0, 0))
        assert tuple(f.pixels[0, 0]) == (10, 20, 30)  # frames are copies, not views of the ring
    finally:
        src.close()


def test_gray_frames_are_two_dimensional():
    ring = RingWriter(c=1)
    src = ModFrameSource(ring.info())
    src.open()
    try:
        ring.write(7, np.full((4, 8, 1), 9, np.uint8))
        f = src.next_after(0, timeout=2.0)
        assert f.pixels.shape == (4, 8) and int(f.pixels[0, 0]) == 9
    finally:
        src.close()
        ring.close()


def test_the_newest_of_several_writes_is_read(ring):
    src = ModFrameSource(ring.info())
    src.open()
    try:
        for n in range(1, 6):  # more writes than slots
            ring.write(n, rgb(n, n, n))
        f = src.next_after(0, timeout=2.0)
        while f.game_frame != 5:
            f = src.next_after(f.index, timeout=2.0)
        assert tuple(f.pixels[0, 0, :3]) == (5, 5, 5)
    finally:
        src.close()


def test_no_frame_times_out(ring):
    src = ModFrameSource(ring.info())
    src.open()
    try:
        with pytest.raises(FrameTimeout):
            src.next_after(0, timeout=0.1)
    finally:
        src.close()
    with pytest.raises(FrameTimeout):
        src.next_after(0, timeout=0.1)  # closed


def test_a_header_mismatch_is_refused(ring):
    src = ModFrameSource(ring.info(width=16, slot_bytes=SLOT_HEADER + 16 * 4 * 3))
    with pytest.raises(OSError, match="unexpected header"):
        src.open()
    src.close()
