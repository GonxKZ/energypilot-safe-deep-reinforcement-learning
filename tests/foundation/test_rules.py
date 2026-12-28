"""The two simplest controls, with their orders worked out by hand."""

import numpy as np
import pytest

from energypilot.contracts.control import Controller, View
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Start
from energypilot.registry import Choice
from energypilot.simulation.batch import BatchSimulator
from tests.contracts.banks import APPLIANCE, CAR, still_bank, with_session
from tests.contracts.doubles import NoForecast


def control(name: str, **settings: str) -> Controller:
    return Choice(name=name, settings={**settings}).make("energypilot.controllers")


def view_of(bank: ScenarioBank) -> View:
    simulator = BatchSimulator(bank, NoForecast(), 1)
    simulator.place(np.array([0]), Start(scenario=np.array([0])))
    return simulator.view()


def parked(*, stored: float, target: float, rows: int) -> ScenarioBank:
    """A car that has just come. Its charger takes from 1.4 to 7 kW and loses a fifth."""
    return with_session(still_bank(), first=24, rows=rows, arrival=stored, target=target)


def test_idle_leaves_the_battery_still() -> None:
    order = control("idle").act(view_of(still_bank()))

    assert order.battery_low_kw.tolist() == order.battery_high_kw.tolist() == [[0.0]]


def test_self_consumption_lets_the_battery_follow_the_meter() -> None:
    order = control("self-consumption").act(view_of(still_bank()))

    assert (order.battery_low_kw.tolist(), order.battery_high_kw.tolist()) == ([[-5.0]], [[5.0]])


CASES = [
    # 10 kWh more in the car are 12.5 at the meter.
    pytest.param(20.0, 30.0, 5, 7.0, 2.5, id="far from what was asked for"),
    pytest.param(26.0, 30.0, 5, 5.0, 1.4, id="an even share under the least power is raised to it"),
    pytest.param(29.6, 30.0, 5, 1.4, 1.4, id="the last kWh use the least power"),
    pytest.param(30.0, 30.0, 5, 0.0, 0.0, id="nothing left to do"),
    pytest.param(30.0 - 1e-12, 30.0, 5, 0.0, 0.0, id="a rounding error is not a reason to charge"),
    pytest.param(35.0, 30.0, 5, 0.0, 0.0, id="it came with more than it needs"),
]


@pytest.mark.parametrize(("stored", "target", "rows", "flat_out", "even"), CASES)
def test_the_car_charges_flat_out_or_in_even_parts(stored: float, target: float, rows: int, flat_out: float, even: float) -> None:
    view = view_of(parked(stored=stored, target=target, rows=rows))

    def asked(name: str, **settings: str) -> float:
        return float(control(name, **settings).act(view).device_kw[0, 0, CAR])

    assert asked("idle") == pytest.approx(flat_out)
    assert asked("self-consumption", charge="flat-out") == pytest.approx(flat_out)
    assert asked("self-consumption", charge="even") == pytest.approx(even)


def test_the_car_is_spread_over_the_stay_unless_told_otherwise() -> None:
    view = view_of(parked(stored=20.0, target=30.0, rows=5))

    assert control("self-consumption").act(view).device_kw[0, 0, CAR] == pytest.approx(2.5)


def test_an_appliance_with_no_least_power_takes_exactly_its_share() -> None:
    bank = with_session(still_bank(step_hours=0.25), where=(0, 0, APPLIANCE), first=96, rows=8, arrival=0.0, target=1.0)

    assert control("self-consumption").act(view_of(bank)).device_kw[0, 0, APPLIANCE] == pytest.approx(0.5)


@pytest.mark.parametrize("name", ["idle", "self-consumption"])
def test_an_absent_car_gets_no_power(name: str) -> None:
    assert not control(name).act(view_of(still_bank())).device_kw.any()
