"""Dynamic programming against a day worked out by hand, a finer grid and the problems it cannot solve."""

from dataclasses import replace

import numpy as np
import pytest

from energypilot.contracts.control import Oracle
from energypilot.contracts.scenario import ScenarioBank
from energypilot.controllers.follow import Follow
from energypilot.outcomes.bill import bill
from energypilot.registry import Choice
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import still_bank, with_batteries, with_series, with_session
from tests.contracts.pieces import boxes, community, lone_battery, rule, simulate


def dynamic_program(**settings: int) -> Oracle:
    oracle: Oracle = Choice(name="dynamic-program", settings={**settings}).make("energypilot.oracles")
    return oracle


def alone(bank: ScenarioBank) -> ScenarioBank:
    """The same homes, with their real batteries, but without cars, appliances, limits or a price for the peak."""
    nobody = lone_battery().devices
    empty = {name: np.zeros_like(getattr(bank.devices, name)) for name in ("plugged", "departs", "declared_rows")}
    nothing = {name: np.zeros_like(getattr(bank.devices, name)) for name in ("target_kwh", "reachable_kwh")}
    assert np.isnan(nobody.arrival_kwh).all()
    never = np.full_like(bank.devices.arrival_kwh, np.nan)
    free = with_series(bank, home_import_kw=np.inf, community_import_kw=np.inf)
    return replace(free, peak_price=np.zeros(len(bank.ids)), devices=replace(bank.devices, arrival_kwh=never, **empty, **nothing))


def test_a_day_by_hand() -> None:
    """Four rows of an hour at 0.10, 0.50, 0.10 and 0.30, with a demand of 2 kW, and 1 kWh above the reserve at the start.

    A kWh that is stored costs 0.10 / 0.9 = 0.11 in a cheap row, and at the end it is worth 0.25, the mean price. So both
    cheap rows charge flat out. A kWh that is given back takes 1 / 0.9 = 1.11 out of the battery, worth 0.28: less than what
    it saves in both dear rows, so they cover the whole demand, and no more, because selling pays nothing.
    """
    prices = np.full(52, 0.25)
    prices[24:28] = 0.10, 0.50, 0.10, 0.30
    bank = with_series(still_bank(rows=4), load_kw=2.0, buy=prices)
    bank = with_batteries(bank, start_kwh=np.array([[2.0]]))

    plan = dynamic_program().solve(bank)

    stored = np.array([2 + 4.5, 6.5 - 2 / 0.9, 6.5 - 2 / 0.9 + 4.5, 6.5 - 4 / 0.9 + 4.5])
    assert plan.power_kw[0, 24:28, 0, 0].tolist() == pytest.approx([5, -2, 5, -2], abs=1e-6)
    assert plan.stored_kwh[0, 24:28, 0, 0].tolist() == pytest.approx(stored.tolist(), abs=1e-6)
    assert plan.objective[0] == pytest.approx(0.10 * 7 + 0.10 * 7 + 0.25 * (2 - stored[-1]), abs=1e-6)


def test_it_costs_no_more_than_the_rules_and_a_finer_grid_changes_it_little() -> None:
    bank = alone(community(scenarios=3, homes=2, days=3))

    usual, finer = dynamic_program().solve(bank), dynamic_program(energies=257, powers=161).solve(bank)

    assert usual.objective == pytest.approx(finer.objective, rel=2e-3)
    for name in ("idle", "self-consumption", "tuned-rule"):
        played = run_episodes(simulate(bank, forecaster="perfect"), rule(name), boxes())
        assert (usual.objective < bill(played, bank).sum(1)).all()


def test_following_its_plan_costs_what_it_says() -> None:
    bank = alone(community(scenarios=4, homes=2, days=7))
    plan = dynamic_program().solve(bank)

    followed = run_episodes(simulate(bank), Follow(plan, "dynamic-program"), boxes())

    assert bill(followed, bank).sum(1) == pytest.approx(plan.objective, rel=0.01)


def test_what_it_cannot_solve_is_refused_and_named() -> None:
    lone = still_bank()

    def refused(bank: ScenarioBank) -> str:
        with pytest.raises(ValueError, match="only solves a battery that is alone") as error:
            dynamic_program().solve(bank)
        return str(error.value)

    assert "has devices:" in refused(with_session(lone, first=30, rows=3, arrival=1.0, target=2.0))
    assert "has limits:" in refused(with_series(lone, community_import_kw=5.0))
    assert "has limits:" in refused(with_series(lone, home_export_kw=5.0))
    assert "has a price for the peak:" in refused(replace(lone, peak_price=np.array([1.0])))
    assert "has devices and limits and a price for the peak: use window-lp" in refused(community())
    # What happens outside the window does not matter.
    outside = with_session(lone, first=2, rows=3, arrival=1.0, target=2.0)
    assert dynamic_program().solve(outside).objective.tolist() == [0.0]
