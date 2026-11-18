import pytest

from hollow_knight_rl_plus.core import keys as K


def test_as_key_normalises_both_forms():
    assert K.as_key("signals/player_hp") == ("signals", "player_hp")
    assert K.as_key(("signals", "player_hp")) == ("signals", "player_hp")
    assert K.key_str(("a", "b")) == "a/b"


@pytest.mark.parametrize("bad", ["", "a//b", "/a", ("a", ""), ("a/b",), ()])
def test_as_key_rejects_malformed(bad):
    with pytest.raises(ValueError):
        K.as_key(bad)


def test_as_key_rejects_non_strings():
    with pytest.raises(TypeError):
        K.as_key(["a", "b"])  # type: ignore[arg-type]


def test_is_under():
    assert K.is_under("mask/loss/nstep", K.MASK_LOSS)
    assert K.is_under(K.MASK_LOSS, K.MASK_LOSS)
    assert not K.is_under("mask/lossy", K.MASK_LOSS)


@pytest.mark.parametrize(
    "key,persisted",
    [
        ("obs/pixels", True),
        ("reward", True),
        ("action/index", True),
        ("mask/action", True),
        ("mask/valid_action", True),
        ("mask/frame", True),
        ("extra/video", True),
        ("behavior/log_prob", True),
        ("mask/observed", False),
        ("mask/loss/nstep", False),
        ("bootstrap/reward", False),
        ("pred/q", False),
        ("next_state/core/h", False),
        ("info/index", False),
        ("aux/spr/z", False),
    ],
)
def test_persistence(key, persisted):
    assert K.is_persisted(key) is persisted


def test_loss_mask_key():
    assert K.loss_mask_key("nstep") == ("mask", "loss", "nstep")
