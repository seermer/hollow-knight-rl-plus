import pytest
import torch

from hollow_knight_rl_plus.ops.sum_tree import SumTree


@pytest.mark.parametrize("capacity", [1, 2, 5, 8, 1000])
def test_total_and_proportional_sampling(capacity):
    tree = SumTree(capacity)
    w = torch.rand(capacity, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    w[:: max(capacity // 3, 1)] = 0.0
    if w.sum() == 0:
        w[-1] = 1.0
    tree.set(torch.arange(capacity), w)
    assert tree.total() == pytest.approx(float(w.sum()))
    draws = tree.sample(20000, torch.Generator().manual_seed(1))
    assert (w[draws] > 0).all()  # zero-weight slots are never drawn
    freq = torch.bincount(draws, minlength=capacity).double() / draws.numel()
    if capacity <= 8:
        assert torch.allclose(freq, w / w.sum(), atol=0.02)


def test_find_boundaries():
    tree = SumTree(4)
    tree.set(torch.arange(4), torch.tensor([1.0, 0.0, 2.0, 1.0]))
    assert tree.find(torch.tensor([0.0, 0.999, 1.0, 2.999, 3.0, 3.999])).tolist() == [0, 0, 2, 2, 3, 3]


def test_updates_last_write_wins_and_validation():
    tree = SumTree(4)
    tree.set(torch.tensor([1, 1, 2]), torch.tensor([5.0, 3.0, 1.0]))
    assert tree.get(torch.tensor([1, 2])).tolist() == [3.0, 1.0] and tree.total() == 4.0
    with pytest.raises(IndexError):
        tree.set(torch.tensor([4]), torch.tensor([1.0]))
    with pytest.raises(ValueError):
        tree.set(torch.tensor([0]), torch.tensor([-1.0]))
    tree.clear()
    with pytest.raises(ValueError):
        tree.sample(1)
