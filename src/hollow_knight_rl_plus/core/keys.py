"""Key names and key normalisation (spec 01 §1).

A key is a tuple of strings (a TensorDict nested key). In docs and config it is
written with ``/``: ``"signals/player_hp"`` is ``("signals", "player_hp")``.
Components take key names as constructor arguments with the constants below as
defaults, so a step can be re-pointed without code changes.
"""

from __future__ import annotations

from collections.abc import Iterable

Key = str | tuple[str, ...]
NormKey = tuple[str, ...]

SEP = "/"


def as_key(key: Key) -> NormKey:
    """Normalise ``"a/b"`` or ``("a", "b")`` to ``("a", "b")``."""
    if isinstance(key, str):
        parts = tuple(key.split(SEP))
    elif isinstance(key, tuple):
        parts = key
    else:
        raise TypeError(f"key must be a str or tuple of str, got {type(key).__name__}: {key!r}")
    if not parts or any(not isinstance(p, str) or not p or SEP in p for p in parts):
        raise ValueError(f"invalid key {key!r}: parts must be non-empty strings without {SEP!r}")
    return parts


def key_str(key: Key) -> str:
    """The ``/`` form of a key, for messages and config."""
    return SEP.join(as_key(key))


def as_keys(keys: Iterable[Key]) -> tuple[NormKey, ...]:
    return tuple(as_key(k) for k in keys)


def is_under(key: Key, prefix: Key) -> bool:
    """True if ``key`` equals ``prefix`` or is nested below it."""
    k, p = as_key(key), as_key(prefix)
    return k[: len(p)] == p


# --- Top-level record keys (01 §1.1, §4) ---------------------------------------
OBS: NormKey = ("obs",)
PIXELS: NormKey = ("obs", "pixels")
ACTION: NormKey = ("action",)
REWARD: NormKey = ("reward",)
TERMINATED: NormKey = ("terminated",)
TRUNCATED: NormKey = ("truncated",)
VALID: NormKey = ("valid",)
IS_INIT: NormKey = ("is_init",)
EPISODE_ID: NormKey = ("episode_id",)
T: NormKey = ("t",)

SIGNALS: NormKey = ("signals",)
EVENTS: NormKey = ("events",)
INPUT: NormKey = ("input",)
TIME: NormKey = ("time",)
BEHAVIOR: NormKey = ("behavior",)
STATE: NormKey = ("state",)
NEXT_STATE: NormKey = ("next_state",)
MASK: NormKey = ("mask",)
INFO: NormKey = ("info",)
PRED: NormKey = ("pred",)
BOOTSTRAP: NormKey = ("bootstrap",)
TARGET: NormKey = ("target",)
LOSS: NormKey = ("loss",)
METRIC: NormKey = ("metric",)
AUX: NormKey = ("aux",)
EXTRA: NormKey = ("extra",)

# --- Leaves with fixed meaning ---------------------------------------------------
MASK_ACTION: NormKey = ("mask", "action")
MASK_OBSERVED: NormKey = ("mask", "observed")
MASK_FRAME: NormKey = ("mask", "frame")
MASK_VALID_ACTION: NormKey = ("mask", "valid_action")
MASK_LOSS: NormKey = ("mask", "loss")  # one leaf per restricting step: mask/loss/<step>

BOOTSTRAP_REWARD: NormKey = ("bootstrap", "reward")
BOOTSTRAP_DISCOUNT: NormKey = ("bootstrap", "discount")
BOOTSTRAP_OFFSET: NormKey = ("bootstrap", "offset")

BEHAVIOR_POLICY_VERSION: NormKey = ("behavior", "policy_version")
BEHAVIOR_LOG_PROB: NormKey = ("behavior", "log_prob")

TIME_STALE: NormKey = ("time", "stale")

INFO_INDEX: NormKey = ("info", "index")
INFO_PRIORITY_WEIGHT: NormKey = ("info", "priority_weight")
INFO_PRIORITY: NormKey = ("info", "priority")  # new priority per position, sent to DataSource.feedback

#: Keys every step record carries (01 §4). ``action`` stands for its nested fields.
RECORD_REQUIRED: tuple[NormKey, ...] = (OBS, ACTION, REWARD, TERMINATED, TRUNCATED, VALID, IS_INIT, EPISODE_ID, T)

#: The episode-boundary flags: non-privileged whatever their producer reads (01 §2).
EPISODE_BOUNDARY: tuple[NormKey, ...] = (TERMINATED, TRUNCATED, IS_INIT)

# --- Persistence (01 §1.1 rules) -------------------------------------------------
#: Namespaces that exist only inside an update.
EPHEMERAL_NAMESPACES: frozenset[str] = frozenset(
    {"next_state", "pred", "target", "loss", "metric", "aux", "info", "bootstrap"}
)
#: Ephemeral leaves inside otherwise persisted namespaces (written by samplers and prepare steps).
EPHEMERAL_PREFIXES: tuple[NormKey, ...] = (MASK_OBSERVED, MASK_LOSS)


#: Namespaces of scalars (losses, metrics). They are keys like any other for validation, but are
#: stored in the unbatched ``LearnerContext.scalars`` TensorDict, not in the ``[B, T]`` batch.
SCALAR_NAMESPACES: frozenset[str] = frozenset({"loss", "metric"})


def is_scalar(key: Key) -> bool:
    return as_key(key)[0] in SCALAR_NAMESPACES


def is_persisted(key: Key) -> bool:
    """Whether a key is stored by sinks (as opposed to living only inside an update)."""
    k = as_key(key)
    if k[0] in EPHEMERAL_NAMESPACES:
        return False
    return not any(is_under(k, p) for p in EPHEMERAL_PREFIXES)


def loss_mask_key(step_name: str) -> NormKey:
    """The ``mask/loss/<step>`` leaf owned by one restricting step (01 §4.2)."""
    return (*MASK_LOSS, *as_key(step_name))
