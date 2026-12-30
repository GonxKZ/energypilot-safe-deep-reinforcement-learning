"""The linear problem of a whole window against dynamic programming, and followed on the exact physics."""

from dataclasses import replace

import numpy as np
import pytest

from energypilot.contracts.control import Oracle
from energypilot.contracts.scenario import ScenarioBank
from energypilot.controllers.follow import Follow
from energypilot.outcomes.bill import bill
from energypilot.outcomes.budgets import ServiceBudgets
from energypilot.registry import Choice
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import CAR, still_bank, with_batteries, with_series, with_session
from tests.contracts.pieces import boxes, community, lone_battery, simulate


def oracle(name: str) -> Oracle:
    made: Oracle = Choice(name=name).make("energypilot.oracles")
    return made


def test_it_costs_the_same_as_dynamic_programming_with_a_constant_efficiency() -> None:
    bank = lone_battery()

    linear, exact = oracle("window-lp").solve(bank), oracle("dynamic-program").solve(bank)

    assert linear.objective == pytest.approx(exact.objective, rel=0.005)


@pytest.mark.parametrize("minutes", [60, 30])
def test_following_its_plan_costs_what_it_says(minutes: int) -> None:
    bank = community(scenarios=4, homes=4, days=7, step_minutes=minutes)
    plan = oracle("window-lp").solve(bank)

    followed = run_episodes(simulate(bank), Follow(plan, "window-lp"), boxes())

    assert bill(followed, bank).sum(1) == pytest.approx(plan.objective, rel=0.01)
    missing, above = ServiceBudgets().costs(followed).sum((0, 1, 2)) / followed.flows.live.sum()
    assert missing < 0.001
    assert above < 0.01


def test_a_car_that_was_already_there_and_the_one_that_comes_after_it() -> None:
    """The first car has been charging since row 20, so it has 22.4 of the 24 kWh it wants. The next one brings 10 of 18."""
    bank = with_batteries(still_bank(), power_kw=np.array([[0.0]]))
    bank = with_session(bank, first=20, rows=7, arrival=0.0, target=24.0)
    bank = with_session(bank, first=27, rows=5, arrival=10.0, target=18.0)

    plan = oracle("window-lp").solve(bank)

    held = plan.stored_kwh[0, 24:33, 0, 1 + CAR]
    assert held[2] == pytest.approx(24.0)
    assert held[3] >= 10.0
    assert held[7] == pytest.approx(18.0)
    assert held[8] == 0.0
    assert plan.power_kw[0, 24:33, 0, 1 + CAR].sum() == pytest.approx(1.6 / 0.8 + 8.0 / 0.8)


def test_every_billing_period_pays_its_own_peak() -> None:
    turn = np.concatenate([np.arange(24 + 8, 0, -1), np.arange(8, 0, -1), np.arange(72 - 40, 0, -1)])
    load = np.ones(72)
    load[[26, 34, 45]] = 3.0, 4.0, 2.0
    bank = with_series(still_bank(), load_kw=load[:, None], period_rows_left=turn)
    bank = with_batteries(bank, power_kw=np.array([[0.0]]))
    bank = replace(bank, peak_price=np.array([10.0]), peak_floor_kw=np.array([2.5]), peak_share=np.array([0.5]))

    plan = oracle("window-lp").solve(bank)

    energy = 0.25 * float(load[24:48].sum())
    assert plan.objective[0] == pytest.approx(energy + 5.0 * (3.0 + 4.0 + 2.5))


def test_a_plan_does_not_spend_the_reserve_however_long_it_is() -> None:
    """At its reserve of 1 kWh the battery loses a hundredth in an hour. It has to put it back before it loses any more."""
    dear = np.where(np.arange(72) % 8 < 4, 0.50, 0.20)
    bank = with_batteries(with_series(still_bank(), load_kw=1.0, buy=dear), self_discharge_per_hour=0.01)

    stored = oracle("window-lp").solve(bank).stored_kwh[0, 24:48, 0, 0]

    assert stored.min() == pytest.approx(0.99)


def test_a_battery_that_cannot_charge_does_lose_its_reserve() -> None:
    bank = with_batteries(still_bank(), power_kw=np.zeros((1, 1)), start_kwh=np.ones((1, 1)), self_discharge_per_hour=0.01)

    assert oracle("window-lp").solve(bank).stored_kwh[0, 47, 0, 0] == pytest.approx(0.99**24)


def test_it_knows_the_future() -> None:
    bank: ScenarioBank = lone_battery()

    assert Follow(oracle("window-lp").solve(bank), "window-lp").causal is False
