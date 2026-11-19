import pytest
import torch

from hollow_knight_rl_plus.ops.distributional import project_categorical
from hollow_knight_rl_plus.ops.frames import stack_frames


def frames_of(ids):
    """[1, T, 1, 1] frames whose value is the frame id."""
    return torch.tensor(ids, dtype=torch.float32).reshape(1, -1, 1, 1)


def test_stack_within_episode():
    out, ctx = stack_frames(frames_of([1, 2, 3, 4, 5]), torch.zeros(1, 5, dtype=torch.bool), k=3)
    assert out.shape == (1, 5, 3, 1)
    assert out[0, 4, :, 0].tolist() == [3, 4, 5]  # oldest first
    assert ctx[0].tolist() == [False, False, True, True, True]


@pytest.mark.parametrize("fill,expected", [("repeat", [10, 10, 11]), ("zeros", [0, 10, 11])])
def test_episode_start_is_respected(fill, expected):
    is_init = torch.tensor([[False, False, True, False]])
    out, ctx = stack_frames(frames_of([1, 2, 10, 11]), is_init, k=3, fill=fill)
    assert out[0, 3, :, 0].tolist() == expected
    assert out[0, 2, :, 0].tolist() == ([10, 10, 10] if fill == "repeat" else [0, 0, 10])
    assert ctx[0].tolist() == [False, False, True, True]  # an episode start supplies its own context


def test_padding_counts_as_missing_context():
    observed = torch.tensor([[False, True, True, True]])
    _, ctx = stack_frames(frames_of([0, 1, 2, 3]), torch.zeros(1, 4, dtype=torch.bool), k=2, observed=observed)
    assert ctx[0].tolist() == [False, False, True, True]
    is_init = torch.tensor([[False, True, False, False]])  # padding before an episode start does not matter
    _, ctx = stack_frames(frames_of([0, 1, 2, 3]), is_init, k=3, observed=observed)
    assert ctx[0].tolist() == [False, True, True, True]


def test_stale_frames_in_the_stack_remove_context():
    stale = torch.tensor([[False, True, False, False, False]])
    _, ctx = stack_frames(frames_of([0, 1, 2, 3, 4]), torch.zeros(1, 5, dtype=torch.bool), k=2, stale=stale)
    assert ctx[0].tolist() == [False, False, False, True, True]  # t=1 is stale; t=2 stacks it
    is_init = torch.tensor([[False, False, True, False, False]])  # stale frame of a previous episode is not used
    _, ctx = stack_frames(frames_of([0, 1, 2, 3, 4]), is_init, k=2, stale=stale)
    assert ctx[0].tolist() == [False, False, True, True, True]


def test_k1_is_identity():
    f = torch.randn(2, 4, 3, 5, 5)
    out, ctx = stack_frames(f, torch.zeros(2, 4, dtype=torch.bool), k=1)
    assert torch.equal(out, f) and ctx.all()


def test_projection_preserves_mass_and_mean():
    support = torch.linspace(-10, 10, 51)
    probs = torch.softmax(torch.randn(4, 51), -1)
    reward = torch.tensor([0.0, 1.0, -2.5, 0.3])
    discount = torch.tensor([0.99, 0.0, 0.5, 0.9])
    out = project_categorical(probs, support, reward, discount)
    assert torch.allclose(out.sum(-1), torch.ones(4))
    expected_mean = reward + discount * (probs * support).sum(-1)
    assert torch.allclose((out * support).sum(-1), expected_mean, atol=1e-4)  # no clipping in this range


@pytest.mark.parametrize("seed", range(10))
def test_projection_handles_any_support_at_its_edges(seed):
    """Float rounding at v_max must not index past the last atom (supports that are not 'nice')."""
    g = torch.Generator().manual_seed(seed)
    for _ in range(20):
        v_min = float(torch.empty(1).uniform_(-20, 0, generator=g))
        v_max = v_min + float(torch.empty(1).uniform_(0.1, 30, generator=g))
        atoms = int(torch.randint(2, 120, (1,), generator=g))
        support = torch.linspace(v_min, v_max, atoms)
        probs = torch.softmax(torch.randn(3, atoms, generator=g), -1)
        reward = torch.tensor([v_max, v_min, v_max + 5.0])
        out = project_categorical(probs, support, reward, torch.tensor([0.0, 0.0, 1.0]))
        assert torch.allclose(out.sum(-1), torch.ones(3), atol=1e-5)
        assert out[0, -1] == pytest.approx(1.0, abs=1e-5) and out[1, 0] == pytest.approx(1.0, abs=1e-5)


def test_projection_exact_atoms_and_clipping():
    support = torch.linspace(0, 4, 5)
    probs = torch.eye(5)[None, 2]  # all mass on z=2
    assert project_categorical(probs, support, torch.tensor([1.0]), torch.tensor([1.0]))[0].tolist() == [0, 0, 0, 1, 0]
    assert project_categorical(probs, support, torch.tensor([9.0]), torch.tensor([1.0]))[0].tolist() == [0, 0, 0, 0, 1]
    assert project_categorical(probs, support, torch.tensor([0.0]), torch.tensor([0.0]))[0].tolist() == [1, 0, 0, 0, 0]


def test_stacking_more_frames_than_the_window_has_pads():
    out, _ = stack_frames(frames_of([7]), torch.ones(1, 1, dtype=torch.bool), k=4, fill="zeros")
    assert out.shape == (1, 1, 4, 1) and out[0, 0, :, 0].tolist() == [0, 0, 0, 7]
