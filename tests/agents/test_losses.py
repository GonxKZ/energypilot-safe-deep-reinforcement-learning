"""The formulas that the algorithms share, against their exact value."""

from itertools import takewhile

import numpy as np
import pytest
import torch
from scipy import stats
from torch import Tensor

from energypilot.agents._losses import advantages, expectile_error, net_of_costs

SHAPE = (2, 12, 5, 3)  # networks, rows, homes and signals


def window() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Rewards, values, values that follow and cuts of windows that end anywhere."""
    noise = torch.Generator().manual_seed(0)
    reward, value, next_value = (torch.randn(SHAPE, dtype=torch.float64, generator=noise) for _ in range(3))
    cut = (torch.rand(SHAPE[:-1], generator=noise) < 0.2).double()
    cut[:, -1] = 1.0
    assert cut[:, :-1].any()
    return reward, value, next_value, cut


@pytest.mark.parametrize(("discount", "kept"), [(0.98, 0.93), (1.0, 1.0), (0.9, 0.0)])
def test_the_advantage_is_the_sum_of_its_definition(discount: float, kept: float) -> None:
    """Equation 16 of Schulman et al. (2015): every later surprise of the same window, each worth less than the one before."""
    reward, value, next_value, cut = window()
    surprise = reward + discount * next_value - value

    exact = torch.zeros(SHAPE, dtype=torch.float64)
    for s, k, e in np.ndindex(SHAPE[:-1]):
        alive = [k, *(row + 1 for row in takewhile(lambda row, s=s, e=e: cut[s, row, e] == 0, range(k, SHAPE[1] - 1)))]
        exact[s, k, e] = sum((discount * kept) ** (row - k) * surprise[s, row, e] for row in alive)

    each = [torch.tensor([number] * 2, dtype=torch.float64) for number in (discount, kept)]
    found = advantages(reward, value, next_value, cut, *each)

    torch.testing.assert_close(found, exact, rtol=0, atol=1e-6)


def test_each_network_has_its_own_discount_and_its_own_lambda() -> None:
    reward, value, next_value, cut = window()

    both = advantages(reward, value, next_value, cut, torch.tensor([0.9, 0.99]), torch.tensor([0.5, 0.95]))

    for s, each in enumerate([(0.9, 0.5), (0.99, 0.95)]):
        window_of_s = [part[s : s + 1] for part in (reward, value, next_value, cut)]
        alone = advantages(*window_of_s, *(torch.tensor([number]) for number in each))
        torch.testing.assert_close(both[s], alone[0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("expectile", [0.5, 0.7, 0.9])
def test_the_value_with_the_smallest_expectile_error_is_the_expectile(expectile: float) -> None:
    """The error is convex, so its minimum is where its slope is zero."""
    sample = torch.randn(1, 500, dtype=torch.float64, generator=torch.Generator().manual_seed(1)).exp()
    exact = float(stats.expectile(sample.numpy().ravel(), expectile))

    def slope(at: float) -> float:
        value = torch.full((1, 1), at, dtype=torch.float64, requires_grad=True)
        error = expectile_error(sample - value, torch.tensor([expectile], dtype=torch.float64)).mean()
        return torch.autograd.grad(error, value)[0].item()

    assert slope(exact) == pytest.approx(0, abs=1e-6)
    assert slope(exact - 0.01) < -1e-3 < 1e-3 < slope(exact + 0.01)


def test_what_is_left_after_paying_the_costs_keeps_its_size_when_the_prices_grow() -> None:
    gain, costs = torch.tensor([[2.0, -1.0]] * 3), torch.tensor([[[1.0, 0.5], [0.0, 2.0]]] * 3)
    prices = torch.tensor([[0.0, 0.0], [1.0, 2.0], [1000.0, 1000.0]])

    left = net_of_costs(gain, costs, prices)

    expected = torch.tensor([[2.0, -1.0], [(2 - 1 - 1) / 4, (-1 - 4) / 4], [(2 - 1500) / 2001, (-1 - 2000) / 2001]])
    torch.testing.assert_close(left, expected)
