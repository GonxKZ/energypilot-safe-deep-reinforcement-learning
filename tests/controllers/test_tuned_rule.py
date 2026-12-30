"""The adjustable rule, with a day worked out by hand for each of its settings."""

from typing import Any

import numpy as np
import pytest

from energypilot.contracts.control import Order
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Start
from energypilot.registry import Choice
from tests.contracts.banks import APPLIANCE, CAR, still_bank, with_batteries, with_series, with_session
from tests.contracts.pieces import simulate

NOW = 24  # the first row that is decided
CHEAP, DEAR = 0.20, 0.50


def order(bank: ScenarioBank, **settings: Any) -> Order:
    """What the rule asks for in the first row. The usual settings, except those of the test, are the simplest ones."""
    plain = {"keep": False, "fill": 0.0, "peak_kw": None, "charge": "even", "feed_devices": True}
    control = Choice(name="tuned-rule", settings=plain | settings).make("energypilot.controllers")
    simulator = simulate(bank, copies=1, forecaster="perfect")
    simulator.place(np.array([0]), Start(scenario=np.array([0])))
    control.reset(np.array([0]), 0)
    return control.act(simulator.view())


def floor(bank: ScenarioBank, **settings: Any) -> float:
    asked = order(bank, **settings)
    assert asked.battery_high_kw.item() == 5.0  # it can always store what is left over
    return asked.battery_low_kw.item()


def car(bank: ScenarioBank, **settings: Any) -> float:
    return order(bank, **settings).device_kw[0, 0, CAR].item()


def day(*prices: tuple[int, float], **series: Any) -> ScenarioBank:
    """Three days in which a kWh costs 0.20, except from each of the given rows on. The first one is now."""
    buy = np.full(72, CHEAP)
    for since, price in prices:
        buy[NOW + since :] = price
    return with_series(still_bank(), buy=buy, **series)


@pytest.mark.parametrize(
    ("prices", "low"),
    [
        pytest.param([(6, 0.25), (7, CHEAP)], 0.0, id="an hour a quarter dearer is worth waiting for"),
        pytest.param([(6, 0.249), (7, CHEAP)], -5.0, id="a bit less than a quarter is not"),
        pytest.param([(23, DEAR), (24, CHEAP)], 0.0, id="the last hour of the next day still counts"),
        pytest.param([(24, DEAR)], -5.0, id="what comes after a day does not"),
        pytest.param([(0, DEAR), (5, CHEAP)], -5.0, id="the dear hour is now"),
        pytest.param([(0, -0.02), (6, 0.01)], 0.0, id="also when they pay for buying"),
    ],
)
def test_keep_does_not_spend_what_will_be_worth_more_later(prices: list[tuple[int, float]], low: float) -> None:
    assert floor(day(*prices), keep=True) == pytest.approx(low)
    assert floor(day(*prices), keep=False) == -5.0


@pytest.mark.parametrize(
    ("fill", "low"),
    [
        pytest.param(0.0, 0.0, id="nothing from the grid"),
        pytest.param(0.5, 3 / 0.9, id="up to half: 3 kWh more are 3.33 at the meter"),
        pytest.param(1.0, 5.0, id="up to the top, at full power"),
    ],
)
def test_fill_buys_in_the_cheapest_hours_before_a_dear_one(fill: float, low: float) -> None:
    empty = {"start_kwh": np.array([[2.0]])}

    assert floor(with_batteries(day((6, DEAR)), **empty), keep=True, fill=fill) == pytest.approx(low)
    # If an hour is cheaper than this one, or none is dearer, it does not buy.
    assert floor(with_batteries(day((2, 0.15), (4, DEAR)), **empty), keep=True, fill=fill) == 0.0
    assert floor(with_batteries(day(), **empty), keep=True, fill=fill) == -5.0


def test_a_battery_that_already_has_that_much_does_not_buy() -> None:
    assert floor(day((6, DEAR)), keep=True, fill=0.4) == 0.0


def test_the_peak_target_lets_the_battery_cover_what_goes_over_it() -> None:
    home = day((6, DEAR), load_kw=4.0)

    assert floor(home, keep=True, peak_kw=None) == 0.0
    assert floor(home, keep=True, peak_kw=4.5) == 0.0
    assert floor(home, keep=True, peak_kw=3.0) == pytest.approx(-1.0)
    # The battery buys only what the home leaves free.
    assert floor(home, keep=True, fill=1.0, peak_kw=4.5) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("load", "rows", "asked"),
    [
        pytest.param(1.0, 10, 3.5, id="the car gets what the home leaves"),
        pytest.param(3.5, 10, 0.0, id="and waits if that is less than its least power"),
        pytest.param(3.5, 2, 6.0, id="but not if it would leave without its energy"),
    ],
)
def test_the_peak_target_cuts_what_the_devices_take_together(load: float, rows: int, asked: float) -> None:
    bank = with_session(day(load_kw=load), first=NOW, rows=rows, arrival=20.0, target=30.4)  # 13 kWh at the meter

    assert car(bank, charge="flat-out", peak_kw=4.5) == pytest.approx(asked)
    assert car(bank, charge="flat-out", peak_kw=None) == pytest.approx(7.0)


def test_what_the_peak_target_leaves_is_shared_by_what_each_device_can_wait_for() -> None:
    bank = with_session(day(load_kw=0.5), first=NOW, rows=10, arrival=20.0, target=30.4)
    bank = with_session(bank, where=(0, 0, APPLIANCE), first=NOW, rows=10, arrival=0.0, target=2.0)

    asked = order(bank, charge="flat-out", peak_kw=5.0).device_kw[0, 0]

    assert asked.tolist() == pytest.approx([7.0 / 2, 2.0 / 2])  # 9 kW do not fit in 4.5


@pytest.mark.parametrize(("charge", "power"), [("even", 12.5 / 4), ("flat-out", 7.0)])
def test_the_car_charges_in_the_cheapest_hours_of_its_stay(charge: str, power: float) -> None:
    prices = [(0, CHEAP), (4, DEAR), (12, 0.10)]
    parked = with_session(day(*prices), first=NOW, rows=10, arrival=20.0, target=30.0)  # 12.5 kWh at the meter
    later = with_session(day((0, DEAR), (4, CHEAP)), first=NOW, rows=10, arrival=20.0, target=30.0)

    assert car(parked, charge=charge) == pytest.approx(power)  # the cheaper hours that come after it has gone do not count
    assert car(later, charge=charge) == 0.0


def test_the_cheapest_hours_are_as_many_as_the_car_needs() -> None:
    # 12.5 kWh need two rows of 7 kW. The second cheapest hour of the five is this one.
    bank = with_session(day((0, 0.22), (1, 0.30), (2, 0.15), (3, 0.30)), first=NOW, rows=5, arrival=20.0, target=30.0)

    assert car(bank, charge="even") == pytest.approx(12.5 / 2)
    assert car(bank, charge="flat-out") == pytest.approx(7.0)


def test_the_car_does_not_wait_for_a_cheap_hour_that_would_not_be_enough() -> None:
    bank = with_session(day((0, DEAR), (2, CHEAP)), first=NOW, rows=3, arrival=20.0, target=36.0)  # 20 kWh, and 7 in each row

    assert car(bank, charge="even") == pytest.approx(20 / 3)
    assert car(bank, charge="flat-out") == pytest.approx(7.0)


def test_the_car_takes_the_sun_that_is_left_over_at_any_price() -> None:
    sunny = with_session(day((0, DEAR), (4, CHEAP), load_kw=1.0, pv_kw=4.0), first=NOW, rows=10, arrival=20.0, target=30.0)

    assert car(sunny) == pytest.approx(3.0)


def test_the_battery_may_feed_only_the_home() -> None:
    bank = with_session(day(load_kw=1.0), first=NOW, rows=10, arrival=20.0, target=30.0)

    assert floor(bank, feed_devices=False) == pytest.approx(-1.0)
    assert floor(bank, feed_devices=True) == -5.0


def test_an_absent_car_gets_no_power() -> None:
    assert not order(day()).device_kw.any()
