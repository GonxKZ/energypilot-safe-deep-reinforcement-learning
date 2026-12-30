"""Cars and appliances by hand: energy, capacity, least power and energy given back."""

import pytest

from energypilot.simulation.kernel import DeviceModel, move_device

CAR = DeviceModel(capacity_kwh=40.0, import_kw=7.4, export_kw=5.0, least_kw=1.4, efficiency=0.95)


@pytest.mark.parametrize(
    ("stored", "power", "hours", "after", "flowed"),
    [
        pytest.param(10.0, 4.0, 1.0, 13.8, 4.0, id="stores the efficiency times the power times the hours"),
        pytest.param(10.0, 4.0, 0.25, 10.95, 4.0, id="a quarter of an hour stores a quarter"),
        pytest.param(10.0, 11.0, 1.0, 17.03, 7.4, id="not above the power of the charger"),
        pytest.param(39.0, 4.0, 1.0, 40.0, 1 / 0.95, id="stops when the car is full"),
        pytest.param(10.0, 1.4, 1.0, 11.33, 1.4, id="the least power flows"),
        pytest.param(10.0, 1.4 - 1e-12, 1.0, 11.33, 1.4, id="nor does a rounding error keep it off"),
        pytest.param(10.0, 1.3, 1.0, 10.0, 0.0, id="under the least power nothing flows"),
        pytest.param(10.0, 0.0, 1.0, 10.0, 0.0, id="no order, no flow"),
        pytest.param(10.0, -3.0, 1.0, 10.0 - 3 / 0.95, -3.0, id="gives energy back and loses some on the way"),
        pytest.param(10.0, -8.0, 0.5, 10.0 - 2.5 / 0.95, -5.0, id="not above what it can give back"),
        pytest.param(1.0, -5.0, 1.0, 0.0, -0.95, id="stops when the car is empty"),
    ],
)
def test_one_row_by_hand(stored: float, power: float, hours: float, after: float, flowed: float) -> None:
    assert move_device(CAR, stored, power, hours) == pytest.approx((after, flowed))


def test_a_charger_that_cannot_feed_the_home_gives_nothing_back() -> None:
    assert move_device(CAR._replace(export_kw=0.0), 10.0, -3.0, 1.0) == (10.0, 0.0)
