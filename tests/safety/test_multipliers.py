"""The price of each budget, which rises until its network meets it and falls when there is something to spare."""

from io import BytesIO
from math import inf, nan
from typing import Any

import pytest
import torch
from torch import Tensor

from energypilot.safety.multipliers import Multipliers, MultiplierSettings


def prices(budgets: list[list[float]], **settings: Any) -> Multipliers:
    return Multipliers(torch.tensor(budgets, dtype=torch.float64), MultiplierSettings(**settings))


def spend(multipliers: Multipliers, *rows: list[float]) -> Any:
    """The prices, as nested lists, after a window in which every network has spent that."""
    price: Any = multipliers.update(torch.tensor(rows, dtype=torch.float64))
    return price.tolist()


def buyer(price: Tensor) -> Tensor:
    """Whoever wants 2 kWh and gives up one for each unit of the price: the best x of ``-(x - 2)² / 2 - price * x``."""
    return (2.0 - price).clamp(min=0.0)


def test_it_finds_the_price_with_which_each_network_spends_its_budget() -> None:
    """The best that fits in a budget is ``min(2, budget)`` and its price, ``max(0, 2 - budget)``."""
    budgets = torch.tensor([[1.0], [1.5], [3.0]], dtype=torch.float64)
    multipliers, price = Multipliers(budgets, MultiplierSettings()), torch.zeros_like(budgets)

    for _ in range(4000):
        price = multipliers.update(buyer(price))

    torch.testing.assert_close(price, torch.tensor([[1.0], [0.5], [0.0]], dtype=torch.float64), rtol=0, atol=1e-6)
    torch.testing.assert_close(buyer(price), torch.tensor([[1.0], [1.5], [2.0]], dtype=torch.float64), rtol=0, atol=1e-6)


def test_the_first_prices_by_hand() -> None:
    """Half too much, then twice as much as allowed, and half again. What it grows also counts, but not what it falls."""
    multipliers = prices([[2.0]], proportional=0.25, integral=0.01, derivative=0.1)

    assert spend(multipliers, [3.0]) == [[pytest.approx(0.25 * 0.5 + 0.01 * 0.5 + 0.1 * 0.5)]]
    assert spend(multipliers, [4.0]) == [[pytest.approx(0.25 * 1.0 + 0.01 * 1.5 + 0.1 * 0.5)]]
    assert spend(multipliers, [3.0]) == [[pytest.approx(0.25 * 0.5 + 0.01 * 2.0)]]


def test_a_price_goes_back_to_zero_when_there_is_budget_to_spare_and_no_further() -> None:
    multipliers = prices([[1.0]])
    for _ in range(50):
        assert spend(multipliers, [3.0])[0][0] > 0

    after = [spend(multipliers, [0.0])[0][0] for _ in range(200)]

    assert after[-1] == 0.0
    assert min(after) == 0.0
    assert spend(multipliers, [2.0]) == [[pytest.approx(0.25 + 0.01)]]  # the spare budget is not saved for later


def test_no_price_depends_on_another_network_or_on_another_budget() -> None:
    spent = [[5.0, 0.0], [1.0, 9.0], [2.0, 2.0]]
    budgets = [[1.0, 1.0], [2.0, 3.0], [1.0, 4.0]]
    together = prices(budgets)
    alone = [[prices([[budget]]) for budget in row] for row in budgets]

    for _ in range(3):
        got = spend(together, *spent)
        assert got == [[spend(alone[s][m], [spent[s][m]])[0][0] for m in range(2)] for s in range(3)]
        assert [[price > 0 for price in network] for network in got] == [[True, False], [False, True], [True, False]]


def test_a_budget_of_nothing_is_compared_with_the_floor() -> None:
    assert spend(prices([[0.0]], floor_kwh=0.25, integral=0.0), [0.5]) == [[pytest.approx(0.25 * 2.0)]]


def test_what_is_accumulated_has_a_limit() -> None:
    """If a budget cannot be met, its price does not grow for ever, and it goes down as soon as it can be."""
    multipliers = prices([[1.0]], proportional=0.0, integral=0.01, most_accumulated=10.0)

    assert [spend(multipliers, [5.0])[0][0] for _ in range(4)] == pytest.approx([0.04, 0.08, 0.1, 0.1])
    assert spend(multipliers, [0.0]) == [[pytest.approx(0.09)]]


def test_it_goes_on_where_it_was_left() -> None:
    first, later = [[3.0, 0.5], [1.0, 2.0]], [[2.5, 1.5], [4.0, 0.0]]
    kept = prices([[1.0, 1.0], [2.0, 2.0]], derivative=0.5)
    spend(kept, *first)
    disk = BytesIO()
    torch.save(kept.state(), disk)
    disk.seek(0)

    resumed = prices([[1.0, 1.0], [2.0, 2.0]], derivative=0.5)
    resumed.load_state(torch.load(disk, weights_only=True))

    expected = spend(kept, *later)
    assert spend(resumed, *later) == expected
    assert spend(prices([[1.0, 1.0], [2.0, 2.0]], derivative=0.5), *later) != expected


def test_the_state_of_another_experiment_is_refused() -> None:
    with pytest.raises(ValueError, match="2 networks"):
        prices([[1.0], [1.0]]).load_state(prices([[1.0]]).state())


def test_a_budget_without_limit_is_refused() -> None:
    """Nothing would be a part of it, so its price would not be a number."""
    with pytest.raises(ValueError, match="2 networks"):
        prices([[1.0], [inf]])


@pytest.mark.parametrize("spent", [[[nan], [1.0]], [[inf], [1.0]], [[1.0]]], ids=["not a number", "infinite", "one network"])
def test_a_spending_that_would_spoil_the_prices_is_refused(spent: list[list[float]]) -> None:
    multipliers = prices([[1.0], [1.0]])

    with pytest.raises(ValueError, match="2 networks"):
        spend(multipliers, *spent)

    assert spend(multipliers, [2.0], [1.0]) == [[pytest.approx(0.26)], [0.0]]


def test_the_prices_live_where_the_budgets_do() -> None:
    budgets = torch.ones((2, 1), dtype=torch.float32)

    price = Multipliers(budgets, MultiplierSettings()).update(torch.full((2, 1), 3.0, dtype=torch.float64))

    assert (price.dtype, price.device) == (budgets.dtype, budgets.device)
