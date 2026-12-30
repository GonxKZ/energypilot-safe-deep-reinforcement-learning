"""The best plan known has been carried out, so whoever repeats it pays the same."""

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Controller, Oracle, Plan
from energypilot.contracts.scenario import ScenarioBank
from energypilot.controllers.follow import Follow
from energypilot.outcomes.bill import bill
from energypilot.registry import Choice
from energypilot.simulation.episode import run_episodes
from tests.contracts.pieces import boxes, community, rule, simulate


def plan_of(name: str, bank: ScenarioBank, **settings: int) -> Plan:
    oracle: Oracle = Choice(name=name, settings={**settings}).make("energypilot.oracles")
    return oracle.solve(bank)


def paid(control: Controller, bank: ScenarioBank) -> Floats:
    return bill(run_episodes(simulate(bank, forecaster="perfect"), control, boxes()), bank).sum(1)


def test_it_is_the_cheapest_of_its_two_rivals() -> None:
    bank = community(scenarios=4, homes=4, days=7)

    best = plan_of("best-plan", bank)

    whole, by_rows = paid(Follow(plan_of("window-lp", bank), "window-lp"), bank), paid(rule("mpc"), bank)
    assert best.objective == pytest.approx(np.minimum(whole, by_rows))
    planned = whole < by_rows
    assert planned.any()
    assert paid(Follow(best, "best-plan"), bank)[planned] == pytest.approx(whole[planned])


def test_a_window_that_is_too_long_only_has_the_predictive_control() -> None:
    bank = community(scenarios=2, days=3)

    best = plan_of("best-plan", bank, most_days=2)

    assert best.objective == pytest.approx(paid(rule("mpc"), bank))
    assert paid(Follow(best, "best-plan"), bank) == pytest.approx(best.objective, rel=0.01)
