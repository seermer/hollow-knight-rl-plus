import json

import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.core.specs import (
    Binary,
    Bounded,
    Categorical,
    Composite,
    Meta,
    MultiCategorical,
    Spec,
    Unbounded,
)

LEAVES = [
    Unbounded((3, 4), torch.uint8),
    Unbounded(dtype=torch.float32),
    Bounded((2,), low=-1.0, high=torch.tensor([1.0, 2.0])),
    Bounded((), low=0, high=5, dtype=torch.int32),
    Categorical(6),
    Categorical(4, shape=(2,), mask_key="mask/action"),
    MultiCategorical((3, 2, 5)),
    Binary((2,)),
]


@pytest.mark.parametrize("spec", LEAVES, ids=repr)
@pytest.mark.parametrize("batch", [None, (), (5,), (2, 3)])
def test_zero_and_rand_are_contained(spec, batch):
    b = torch.Size(batch or ())
    for value in (spec.zero(batch), spec.rand(batch, generator=torch.Generator().manual_seed(0))):
        assert value.shape == b + spec.shape
        assert value.dtype == spec.dtype
        assert spec.contains(value)


def test_bounded_zero_may_be_outside_domain_but_rand_is_not():
    spec = Bounded((), low=1.0, high=2.0)
    assert not spec.contains(spec.zero())
    assert spec.contains(spec.rand((1000,)))


@pytest.mark.parametrize("spec", LEAVES, ids=repr)
def test_round_trip_through_json(spec):
    spec = spec.with_meta(provenance="mod", privileged=True, extra={"a": 1})
    restored = Spec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert restored == spec
    assert restored.meta.privileged and restored.meta.extra == {"a": 1}


def test_contains_rejects_wrong_dtype_shape_and_domain():
    c = Categorical(3)
    assert not c.contains(torch.tensor([3]))
    assert not c.contains(torch.tensor([1], dtype=torch.int32))
    assert not Unbounded((3,)).contains(torch.zeros(4))
    assert not MultiCategorical((2, 2)).contains(torch.tensor([0, 2]))
    assert not Unbounded().contains(1.0)


def test_categorical_rand_respects_mask():
    spec = Categorical(5)
    mask = torch.tensor([False, True, False, False, True])
    out = spec.rand((1000,), mask=mask)
    assert set(out.unique().tolist()) == {1, 4}
    with pytest.raises(ValueError):
        spec.rand((1,), mask=torch.zeros(5, dtype=torch.bool))


def test_leaf_compatibility():
    assert Unbounded((3, 84, 84), torch.uint8).compatible(Unbounded((-1, 84, 84), torch.uint8))
    assert Categorical(4).compatible(Unbounded((), torch.int64))
    assert Bounded((), 0.0, 1.0).compatible(Bounded((), -1.0, 1.0))

    res = Bounded((), -2.0, 1.0).compatible(Bounded((), -1.0, 1.0))
    assert not res and "bounds" in res.reasons[0]
    res = Categorical(4).compatible(Categorical(5))
    assert not res and "n=4" in res.reasons[0]
    res = Unbounded((3,), torch.float32).compatible(Categorical(3, shape=(3,)))
    assert not res and len(res.reasons) == 2  # dtype and class
    assert not Unbounded((3, 84)).compatible(Unbounded((-1, 84, 84)))


def test_wildcard_specs_cannot_be_sampled():
    with pytest.raises(ValueError):
        Unbounded((-1, 4)).zero()


def test_meta_is_ignored_by_compatibility_but_not_by_equality():
    a = Unbounded((2,))
    b = a.with_meta(privileged=True)
    assert a.compatible(b) and b.compatible(a)
    assert a != b


@pytest.fixture
def record_spec():
    return Composite(
        obs={"pixels": Unbounded((3, 8, 8), torch.uint8)},
        action=Composite(index=Categorical(4)),
        reward=Unbounded(),
        signals=Composite(player_hp=Unbounded(meta=Meta(provenance="mod", privileged=True))),
    )


def test_composite_access(record_spec):
    assert record_spec["obs/pixels"].shape == (3, 8, 8)
    assert ("action", "index") in record_spec and "action/missing" not in record_spec
    assert "reward/x" not in record_spec  # through a leaf
    assert record_spec.keys() == [("obs", "pixels"), ("action", "index"), ("reward",), ("signals", "player_hp")]
    assert ("obs",) in record_spec.keys(leaves_only=False)
    assert record_spec["signals/player_hp"].meta.privileged


def test_composite_is_immutable(record_spec):
    out = record_spec.set("bootstrap/reward", Unbounded())
    assert "bootstrap/reward" in out and "bootstrap/reward" not in record_spec
    out2 = out.delete("bootstrap/reward")
    assert out2.keys() == record_spec.keys() and "bootstrap" in out2  # the emptied composite remains
    with pytest.raises(KeyError):
        record_spec.set("reward/x", Unbounded())
    with pytest.raises(KeyError):
        record_spec.delete("nope")
    with pytest.raises(TypeError):
        record_spec._children["x"] = Unbounded()  # type: ignore[index]


def test_composite_select_and_merge(record_spec):
    sel = record_spec.select("obs/pixels", "reward")
    assert sel.keys() == [("obs", "pixels"), ("reward",)]
    with pytest.raises(KeyError):
        record_spec.select("nope")
    assert record_spec.select("nope", strict=False).is_empty()

    merged = sel.merge(Composite(t=Unbounded((), torch.int64)))
    assert merged.keys() == [("obs", "pixels"), ("reward",), ("t",)]
    assert sel.merge(record_spec) == record_spec.select(*sel.keys()).merge(record_spec)
    with pytest.raises(ValueError, match="merge conflict at reward"):
        sel.merge(Composite(reward=Unbounded((2,))))


def test_composite_tensors(record_spec):
    td = record_spec.rand((2, 5))
    assert isinstance(td, TensorDict) and td.batch_size == (2, 5)
    assert td["obs", "pixels"].shape == (2, 5, 3, 8, 8)
    assert record_spec.contains(td) and record_spec.contains(record_spec.zero((1,)))
    td["action", "index"] = torch.full((2, 5), 9)
    assert not record_spec.contains(td)
    assert not record_spec.contains(TensorDict({}, batch_size=()))


def test_composite_compatibility(record_spec):
    required = Composite(obs={"pixels": Unbounded((-1, 8, 8), torch.uint8)}, action={"index": Categorical(4)})
    assert record_spec.compatible(required)
    res = record_spec.compatible(Composite(reward=Unbounded((2,)), done=Binary()))
    assert not res
    assert res.reasons == ("reward: shape () does not match required (2,)", "done: missing")
    assert not record_spec.compatible(Unbounded())
    assert not Unbounded().compatible(record_spec)


def test_composite_round_trip(record_spec):
    spec = record_spec.with_meta(description="hk record")
    restored = Spec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert restored == spec and isinstance(restored, Composite)
    assert restored["signals/player_hp"].meta.provenance == "mod"
    with pytest.raises(TypeError):
        Categorical.from_dict(spec.to_dict())
    with pytest.raises(ValueError, match="unknown spec type"):
        Spec.from_dict({"type": "Nope"})


def test_plugin_spec_classes_register_for_from_dict():
    from dataclasses import dataclass

    @dataclass(frozen=True, eq=False, repr=False)
    class PluginLeaf(Unbounded):
        pass

    spec = PluginLeaf((2,))
    assert Spec.from_dict(spec.to_dict()) == spec


def test_conditional_fields_follow_their_selector():
    from hollow_knight_rl_plus.core.specs import Conditional

    cond = Conditional(selector="type", branches={1: Bounded((), 0.05, 0.4), 3: Bounded((), 0.1, 0.6)})
    spec = Composite(type=Categorical(4), duration=cond)
    td = spec.rand((2000,), generator=torch.Generator().manual_seed(0))
    assert spec.contains(td)
    t, d = td["type"], td["duration"]
    assert d[t == 1].max() <= 0.4 and d[t == 3].min() >= 0.1 and (d[(t == 0) | (t == 2)] == 0).all()
    bad = td.clone()
    bad["duration"][bad["type"] == 1] = 0.5  # inside branch 3's range, not branch 1's
    assert cond.contains(bad["duration"]) and not spec.contains(bad)
    assert Spec.from_dict(spec.to_dict()) == spec
    assert cond.compatible(cond) and cond.compatible(Unbounded())
    narrower = Conditional(selector="type", branches={1: Bounded((), 0.0, 1.0)})
    assert not cond.compatible(narrower)  # branch 3 is not allowed
    with pytest.raises(ValueError, match="same shape and dtype"):
        Conditional(selector="type", branches={0: Bounded((), 0, 1), 1: Bounded((2,), 0, 1)})
