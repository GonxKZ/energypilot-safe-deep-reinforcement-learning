"""The best plan known has been carried out, so whoever follows it pays the same."""

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Controller, Oracle, Plan
from energypilot.contracts.scenario import ScenarioBank
from energypilot.controllers.follow import Follow
from energypilot.outcomes.bill import bill
from energypilot.registry import Choice
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import with_batteries
from tests.contracts.pieces import boxes, community, rule, simulate


def plan_of(name: str, bank: ScenarioBank) -> Plan:
    oracle: Oracle = Choice(name=name).make("energypilot.oracles")
    return oracle.solve(bank)


def paid(control: Controller, bank: ScenarioBank) -> Floats:
    return bill(run_episodes(simulate(bank, forecaster="perfect"), control, boxes()), bank).sum(1)


@pytest.mark.parametrize(
    ("idle_efficiency", "row_by_row"),
    [
        pytest.param(0.83, [False, False], id="a battery like the one of the plans"),
        pytest.param(0.50, [False, True], id="one that wastes much more at low power than they think"),
    ],
)
def test_it_is_the_cheapest_of_its_two_rivals_and_can_be_repeated(idle_efficiency: float, row_by_row: list[bool]) -> None:
    bank = community(scenarios=2, days=3)
    bank = with_batteries(bank, efficiency_curve=np.array([[0.0, 0.5, 1.0], [idle_efficiency, 0.88, 0.85]]))

    best = plan_of("best-plan", bank)

    whole, by_rows = paid(Follow(plan_of("window-lp", bank), "window-lp"), bank), paid(rule("mpc"), bank)
    assert (by_rows < whole).tolist() == row_by_row
    assert best.objective == pytest.approx(np.minimum(whole, by_rows))
    assert paid(Follow(best, "best-plan"), bank) == pytest.approx(best.objective, rel=1e-4)
