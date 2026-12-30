"""The linear problem of a community against the same one written again for scipy."""

from dataclasses import replace

import numpy as np
import pytest

from energypilot.controllers._program import Plant, Program, Solution, Window
from tests.controllers.problems import EXCESS, MISSING, broken, cheapest, drawn


def program(plant: Plant, rows: int, *, most_iterations: int | None = None) -> Program:
    return Program(plant, rows=rows, periods=2, missing_price=MISSING, excess_price=EXCESS, most_iterations=most_iterations)


def solved(plant: Plant, window: Window) -> Solution:
    found = program(plant, window.buy.size).solve(window)
    assert found is not None
    return found


@pytest.mark.parametrize("seed", range(50))
def test_it_costs_the_same_as_for_scipy_and_breaks_no_rule(seed: int) -> None:
    plant, window = drawn(seed)

    found = solved(plant, window)

    assert found.cost == pytest.approx(cheapest(plant, window), rel=1e-6, abs=1e-6)
    assert {rule: amount for rule, amount in broken(plant, window, found.x).items() if amount > 1e-6} == {}


def test_the_problems_drawn_have_everything_that_can_happen() -> None:
    windows = [drawn(seed)[1] for seed in range(50)]

    assert any(np.isinf(w.home_import_kw).all() and np.isfinite(w.community_import_kw).all() for w in windows)
    assert any(np.isfinite(w.home_export_kw).all() for w in windows)
    assert any(w.period.any() and w.peak_price > 0 for w in windows)
    assert any((w.buy < 0).any() for w in windows)
    assert any((~np.isnan(w.arrival_kwh[1:]) & w.departs[:-1]).any() for w in windows)  # one comes as another leaves
    assert any((w.final_goal_kwh > 0).any() for w in windows)


def test_the_passes_end_close_to_the_exact_plan() -> None:
    """The exact one says with a whole number whether each charger is on. The passes never cost more than the dearest kWh."""
    extra: list[float] = []
    for seed in range(30):
        plant, window = drawn(seed, rows=12)
        window = replace(window, device_least_kw=0.3 * window.device_high_kw.max(0))
        found = solved(plant, window)
        assert {rule: amount for rule, amount in broken(plant, window, found.x).items() if amount > 1e-6} == {}
        extra.append(found.cost - cheapest(plant, window))

    assert min(extra) > -1e-6
    assert max(extra) < 0.5
    assert np.mean(extra) < 0.05


def test_going_on_from_the_last_solution_costs_the_same_as_starting_again() -> None:
    plant, _ = drawn(3)
    reused = program(plant, 24)

    for seed in range(100, 130):
        _, window = drawn(seed, plant, rows=24)
        found = reused.solve(window)
        assert found is not None
        assert found.cost == pytest.approx(solved(plant, window).cost, rel=1e-6, abs=1e-6)


def test_a_solver_that_gives_up_is_told_and_does_not_spoil_the_next_time() -> None:
    plant, window = drawn(7, rows=24)
    hasty = program(plant, 24, most_iterations=1)

    assert hasty.solve(window) is None
    assert hasty.solve(window) is None


def test_selling_above_the_price_of_buying_is_refused() -> None:
    plant, window = drawn(0)
    sell = window.sell.copy()
    sell[2] = window.buy[2] + 0.01

    with pytest.raises(ValueError, match="a sold kWh is worth more than a bought one"):
        program(plant, window.buy.size).solve(replace(window, sell=sell))


def test_a_charge_curve_that_is_not_concave_is_refused() -> None:
    plant, window = drawn(0)
    curve = np.array([[0.0, 0.2, 0.5, 1.0], [0.4, 0.5, 1.0, 0.2]])

    with pytest.raises(ValueError, match="concave"):
        program(replace(plant, charge_curve=curve), window.buy.size)
