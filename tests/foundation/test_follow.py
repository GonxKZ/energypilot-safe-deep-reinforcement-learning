"""Following a plan by its stored energy, by hand and against the plan that another control left."""

from collections.abc import Sequence

import numpy as np
import pytest

from energypilot.contracts.control import Order, Plan
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Start
from energypilot.controllers.follow import Follow
from energypilot.registry import Choice
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import CAR, still_bank, with_devices, with_session
from tests.contracts.doubles import NoForecast, Replay


def plan(bank: ScenarioBank, stored_kwh: Sequence[float], scenario: int = 0) -> Plan:
    """A plan that only says with how much energy battery, car and appliance end the first row of a scenario."""
    stored = np.zeros((*bank.series.load_kw.shape, 3))
    stored[scenario, bank.first_row[scenario], 0] = stored_kwh
    return Plan(power_kw=np.zeros_like(stored), stored_kwh=stored, objective=np.zeros(len(bank.ids)))


def first_order(bank: ScenarioBank, goal: Sequence[float], scenario: int = 0) -> Order:
    simulator = BatchSimulator(bank, NoForecast(), 1)
    simulator.place(np.array([0]), Start(scenario=np.array([scenario])))
    follow = Follow(plan(bank, goal, scenario), "plan")
    follow.reset(np.array([0]), 0)
    return follow.act(simulator.view())


@pytest.mark.parametrize(
    ("goal", "power"),
    [
        pytest.param(6.8, 2.0, id="1.8 kWh more are 2 at the meter"),
        pytest.param(3.2, -1.62, id="1.8 kWh less give 1.62"),
        pytest.param(5.0, 0.0, id="already there"),
    ],
)
def test_the_battery_gets_the_power_that_ends_with_the_planned_energy(goal: float, power: float) -> None:
    order = first_order(still_bank(scenarios=2), [goal, 0, 0], scenario=1)

    assert order.battery_low_kw.item() == order.battery_high_kw.item() == pytest.approx(power)


@pytest.mark.parametrize(
    ("goal", "power"),
    [
        pytest.param(24.0, 5.0, id="4 kWh more are 5 at the meter"),
        pytest.param(39.0, 7.0, id="more than its charger can give"),
        pytest.param(18.0, -1.6, id="2 kWh less give 1.6"),
        pytest.param(1.0, -3.0, id="more than it can give back"),
    ],
)
def test_so_does_a_car_that_can_also_give_back(goal: float, power: float) -> None:
    bank = with_devices(still_bank(), export_kw=np.array([[[3.0, 0.0]]]))
    bank = with_session(bank, first=24, rows=5, arrival=20.0, target=30.0)

    assert first_order(bank, [5.0, goal, 0.0]).device_kw[0, 0].tolist() == [pytest.approx(power), 0.0]


def test_nothing_is_asked_from_a_car_that_is_not_there() -> None:
    assert not first_order(still_bank(), [5.0, 20.0, 1.0]).device_kw.any()


@pytest.mark.parametrize("minutes", [60, 15])
def test_the_plan_that_another_control_left_can_be_followed(minutes: int) -> None:
    bank: ScenarioBank = Choice(name="synthetic", settings={"days": 7, "step_minutes": minutes}).make("energypilot.scenarios")
    left = Replay().solve(bank)

    trace = run_episodes(
        BatchSimulator(bank, NoForecast(), 3),
        Follow(left, "replay"),
        Choice(name="boxes").make("energypilot.safety"),
        scenarios=np.array([1, 0, 1]),
    )

    goal = left.stored_kwh[trace.flows.scenario, trace.flows.row]
    assert np.abs(trace.flows.battery_kwh - goal[..., 0]).max() < 0.2
    assert np.abs(trace.flows.device_kwh - goal[..., 1:]).max() < 0.2
    assert np.ptp(goal[..., 0]) > 4  # the battery really has something to do
    assert goal[..., 1 + CAR].max() > 30


def test_it_competes_with_the_future_known() -> None:
    follow = Follow(plan(still_bank(), [0, 0, 0]), "replay of a rule")

    assert (follow.name, follow.causal) == ("replay of a rule", False)
