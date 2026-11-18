import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.core.data import SampleRequest
from hollow_knight_rl_plus.core.specs import Binary, Categorical, Composite, Unbounded
from hollow_knight_rl_plus.data.replay import AnchorSampler, ReplayBuffer

SPEC = Composite(
    obs={"pixels": Unbounded((1, 2, 2), torch.uint8)},
    action={"index": Categorical(3)},
    reward=Unbounded(),
    terminated=Binary(),
    truncated=Binary(),
    valid=Binary(),
    is_init=Binary(),
    episode_id=Unbounded((), torch.int64),
    t=Unbounded((), torch.int64),
    mask={"valid_action": Binary()},
)


def episode(eid: int, n_decisions: int) -> TensorDict:
    """n decisions -> n + 1 records; the last is terminated with a placeholder action (01 §4.1)."""
    n = n_decisions + 1
    t = torch.arange(n)
    td = SPEC.zero((n,))
    td["obs", "pixels"] = (eid * 100 + t).to(torch.uint8).reshape(n, 1, 1, 1).expand(n, 1, 2, 2).clone()
    td["episode_id"] = torch.full((n,), eid)
    td["t"] = t
    td["valid"] = torch.ones(n, dtype=torch.bool)
    td["is_init"] = t == 0
    td["terminated"] = t == n - 1
    td["mask", "valid_action"] = t < n - 1
    return td


def ids(batch):
    return batch["obs", "pixels"][..., 0, 0, 0].long()


def test_windows_respect_episode_edges():
    buf = ReplayBuffer(SPEC, capacity=100, seed=0)
    buf.extend(episode(1, 3))  # records t=0..3
    buf.extend(episode(2, 4))  # records t=0..4
    batch = buf.sample(SampleRequest(batch_size=256, window=5, past=2, future=2))
    assert batch.batch_size == (256, 5)
    anchor_ids = ids(batch)[:, 2]
    obs = batch["mask", "observed"]
    assert obs[:, 2].all()
    for row in range(256):
        eid, t = divmod(int(anchor_ids[row]), 100)
        n = 4 if eid == 1 else 5
        assert t < n - 1  # final records (no action) are never anchors
        for d in range(-2, 3):
            real = 0 <= t + d < n
            assert bool(obs[row, d + 2]) is real
            if real:
                assert int(ids(batch)[row, d + 2]) == eid * 100 + t + d
                assert int(batch["info", "index"][row, d + 2]) >= 0
            else:
                assert int(batch["info", "index"][row, d + 2]) == -1
    assert (batch["info", "priority_weight"] == 1).all()


def test_terminal_transitions_are_sampled():
    """The last decision of an episode must be reachable even with a long future margin."""
    buf = ReplayBuffer(SPEC, capacity=50, seed=0)
    buf.extend(episode(2, 3))
    batch = buf.sample(SampleRequest(batch_size=300, window=6, past=0, future=5))
    assert set(ids(batch)[:, 0].tolist()) == {200, 201, 202}


def test_ring_overwrite_turns_lost_records_into_padding():
    buf = ReplayBuffer(SPEC, capacity=6, seed=0)
    buf.extend(episode(1, 3))  # 4 records in slots 0..3
    buf.extend(episode(2, 3))  # 4 records: slots 4, 5, 0, 1 -> episode 1 keeps t=2,3 only
    assert len(buf) == 6
    batch = buf.sample(SampleRequest(batch_size=400, window=3, past=1, future=1))
    for row in range(400):
        eid, t = divmod(int(ids(batch)[row, 1]), 100)
        assert (eid, t) != (1, 3) and (eid != 1 or t == 2)  # only t=2 of episode 1 is a live anchor
        if eid == 1:
            assert batch["mask", "observed"][row].tolist() == [False, True, True]  # t=1 was overwritten


def test_invalid_and_stale_records_are_not_anchors():
    spec = SPEC.set("time/stale", Binary())
    buf = ReplayBuffer(spec, capacity=20, seed=0)
    td = episode(1, 5)
    td["valid"][1] = False
    td.set(("time", "stale"), torch.arange(6) == 2)
    buf.extend(td)
    anchors = set(ids(buf.sample(SampleRequest(batch_size=300, window=1)))[:, 0].tolist())
    assert anchors == {100, 103, 104}


def test_retroactive_invalidation_via_update():
    buf = ReplayBuffer(SPEC, capacity=20, seed=0)
    index = buf.extend(episode(1, 5))
    buf.update(index[3:], valid=torch.zeros(3, dtype=torch.bool))
    batch = buf.sample(SampleRequest(batch_size=200, window=2, future=1))
    assert set(ids(batch)[:, 0].tolist()) == {100, 101, 102}
    assert not batch["valid"][ids(batch)[:, 1] >= 103, 1].any()  # stored records changed too
    with pytest.raises(KeyError):
        buf.update(index[:1], mask=torch.zeros(1, dtype=torch.bool))  # not a top-level leaf


def test_priorities_shift_sampling_and_weights():
    sampler = AnchorSampler(prioritized=True, alpha=1.0, beta=1.0)
    buf = ReplayBuffer(SPEC, capacity=20, sampler=sampler, seed=0)
    index = buf.extend(episode(1, 4))  # anchors t=0..3
    batch = buf.sample(SampleRequest(batch_size=8, window=2, future=1))
    # padding entries (-1) are ignored; anchor t=1 gets a large priority
    info = batch["info", "index"]
    prio = torch.where(info == index[1], 9.0, 1.0)
    buf.update(info.clone().fill_(-1), priority=prio)  # all padding: no effect
    buf.update(index[:4], priority=torch.tensor([1.0, 9.0, 1.0, 1.0]))
    batch = buf.sample(SampleRequest(batch_size=2000, window=1))
    frac = (ids(batch)[:, 0] == 101).double().mean()
    assert frac == pytest.approx(9 / 12, abs=0.03)
    w = batch["info", "priority_weight"][:, 0]
    assert w[ids(batch)[:, 0] == 101].max() < w[ids(batch)[:, 0] == 100].min()  # rarer -> larger weight
    assert w.max() == pytest.approx(1.0)
    # new records enter at the maximum priority seen
    new = buf.extend(episode(2, 1))
    assert sampler.priority[new[0]] == pytest.approx(9.0 + sampler.eps)


def test_keys_selection_device_and_clear():
    buf = ReplayBuffer(SPEC, capacity=20, seed=0)
    buf.extend(episode(1, 3))
    batch = buf.sample(SampleRequest(batch_size=4, window=2, keys=("obs/pixels", "reward"), device="cpu"))
    assert set(batch.keys(True, True)) == {
        ("obs", "pixels"),
        "reward",
        ("mask", "observed"),
        ("info", "index"),
        ("info", "priority_weight"),
    }
    buf.clear()
    assert len(buf) == 0
    with pytest.raises(RuntimeError):
        buf.sample(SampleRequest(batch_size=1, window=1))


def test_state_round_trip():
    buf = ReplayBuffer(SPEC, capacity=10, sampler=AnchorSampler(prioritized=True), seed=3)
    idx = buf.extend(episode(1, 4))
    buf.update(idx, priority=torch.arange(5.0))
    sd = buf.state_dict()
    a = buf.sample(SampleRequest(batch_size=16, window=3, past=1, future=1))
    other = ReplayBuffer(SPEC, capacity=10, sampler=AnchorSampler(prioritized=True))
    other.load_state_dict(sd)
    b = other.sample(SampleRequest(batch_size=16, window=3, past=1, future=1))
    assert (a == b).all()


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="episode_id"):
        ReplayBuffer(SPEC.delete("episode_id"), capacity=4)
    buf = ReplayBuffer(SPEC, capacity=4)
    with pytest.raises(ValueError):
        buf.extend(episode(1, 5))
    with pytest.raises(ValueError):
        SampleRequest(batch_size=1, window=2, past=1, future=1)
