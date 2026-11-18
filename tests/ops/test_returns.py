import pytest
import torch

from hollow_knight_rl_plus.ops.returns import gather_time, nstep_bootstrap


def reference(reward, term, trunc, valid, valid_action, observed, is_init, n, gamma, stale=None):
    """Literal per-position reading of the 01 §4.2 table, for one row."""
    T = len(reward)
    out = []
    for t in range(T):
        stale = stale or [False] * T
        valid = [v and not s for v, s in zip(valid, stale, strict=True)]
        if not (valid[t] and valid_action[t] and observed[t]):
            out.append((0.0, 0.0, 0, False))
            continue
        acc, disc, result = 0.0, 1.0, None
        for k in range(1, n + 1):
            j = t + k
            if j >= T or not observed[j] or is_init[j]:
                result = (0.0, 0.0, 0, False)  # horizon unknown / crosses episodes
                break
            if not valid[j]:
                result = (0.0, 0.0, 0, False)  # crosses invalid data / invalid final record
                break
            acc += disc * reward[j]
            disc *= gamma[j]
            if term[j]:
                result = (acc, 0.0, k, True)
                break
            if trunc[j]:
                result = (acc, disc, k, True)
                break
        out.append(result or (acc, disc, n, True))
    return out


def run(n=3, gamma=0.9, **cols):
    T = len(cols["reward"])
    full = {
        "terminated": [False] * T,
        "truncated": [False] * T,
        "valid": [True] * T,
        "valid_action": [True] * T,
        "observed": [True] * T,
        "is_init": [False] * T,
    }
    full.update({k: v for k, v in cols.items() if k != "reward"})
    t = {k: torch.tensor([v]) for k, v in full.items()}
    return nstep_bootstrap(torch.tensor([cols["reward"]], dtype=torch.float32), n=n, gamma=gamma, **t)


def test_full_horizon():
    b = run(reward=[0.0, 1, 2, 3, 4])
    assert b.mask.tolist() == [[True, True, False, False, False]]
    assert b.offset[0, :2].tolist() == [3, 3]
    assert b.reward[0, 0].item() == pytest.approx(1 + 0.9 * 2 + 0.81 * 3)
    assert b.discount[0, 0].item() == pytest.approx(0.9**3)


def test_termination_stops_and_zeroes_discount():
    b = run(reward=[0.0, 1, 5, 0], terminated=[False, False, True, False], valid_action=[True, True, True, False])
    assert b.mask[0, :3].tolist() == [True, True, False]  # record 2 is final: no transition starts
    assert b.offset[0, :2].tolist() == [2, 1]
    assert b.discount[0, :2].tolist() == [0.0, 0.0]
    assert b.reward[0, 0].item() == pytest.approx(1 + 0.9 * 5)


def test_truncation_with_valid_final_record_bootstraps():
    b = run(reward=[0.0, 1, 1], truncated=[False, False, True], valid_action=[True, True, False])
    assert b.mask[0, :2].tolist() == [True, True]
    assert b.offset[0, 0].item() == 2 and b.discount[0, 0].item() == pytest.approx(0.81)


def test_truncation_with_invalid_final_record_is_unusable():
    b = run(
        reward=[0.0, 1, 1], truncated=[False, False, True], valid=[True, True, False], valid_action=[True, True, False]
    )
    assert b.mask[0].tolist() == [False, False, False]


def test_new_episode_and_padding_block_the_horizon():
    assert run(n=2, reward=[0.0, 1, 1, 1], is_init=[True, False, True, False]).mask[0, 0].item() is False
    assert run(n=2, reward=[0.0, 1, 1, 1], observed=[True, True, False, True]).mask[0, :2].tolist() == [False, False]


def test_zero_gamma_is_one_step_reward():
    b = run(n=3, gamma=0.0, reward=[0.0, 2, 5, 7, 1])
    assert b.reward[0, :2].tolist() == [2.0, 5.0] and b.discount[0, :2].tolist() == [0.0, 0.0]
    assert not b.reward.isnan().any()


def test_per_step_gamma():
    b = nstep_bootstrap(
        torch.tensor([0.0, 1, 1]),
        torch.zeros(3, dtype=torch.bool),
        torch.zeros(3, dtype=torch.bool),
        n=2,
        gamma=torch.tensor([1.0, 0.5, 0.25]),
    )
    assert b.reward[0].item() == pytest.approx(1 + 0.5 * 1)
    assert b.discount[0].item() == pytest.approx(0.5 * 0.25)


@pytest.mark.parametrize("seed", range(20))
def test_matches_reference_on_random_windows(seed):
    g = torch.Generator().manual_seed(seed)
    B, T, n = 6, 9, 3

    def bern(p):
        return torch.rand(B, T, generator=g) < p

    cols = {
        "terminated": bern(0.1),
        "truncated": bern(0.1),
        "valid": ~bern(0.1),
        "valid_action": ~bern(0.1),
        "observed": ~bern(0.05),
        "is_init": bern(0.1),
        "stale": bern(0.05),
    }
    reward = torch.randn(B, T, generator=g, dtype=torch.float64)
    gamma = 0.5 + 0.5 * torch.rand(B, T, generator=g, dtype=torch.float64)
    b = nstep_bootstrap(reward, n=n, gamma=gamma, **cols)
    for i in range(B):
        ref = reference(
            reward[i].tolist(),
            *(cols[k][i].tolist() for k in ("terminated", "truncated", "valid", "valid_action", "observed", "is_init")),
            n=n,
            gamma=gamma[i].tolist(),
            stale=cols["stale"][i].tolist(),
        )
        for t, (r, d, o, m) in enumerate(ref):
            assert (b.reward[i, t].item(), b.discount[i, t].item(), b.offset[i, t].item(), b.mask[i, t].item()) == (
                pytest.approx(r),
                pytest.approx(d),
                o,
                m,
            ), (i, t)


def test_gather_time():
    x = torch.arange(2 * 5 * 3).reshape(2, 5, 3)
    off = torch.tensor([[1, 2, 0, 0, 3], [0, 0, 0, 0, 0]])
    out = gather_time(x, off)
    assert torch.equal(out[0, 0], x[0, 1]) and torch.equal(out[0, 1], x[0, 3])
    assert torch.equal(out[0, 4], x[0, 4])  # clamped past the end
    assert torch.equal(out[1], x[1])
