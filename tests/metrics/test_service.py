"""Who left with what was asked for. What was out of reach is counted apart and blames nobody."""

import numpy as np
import pytest

from energypilot.contracts.scenario import ScenarioBank
from tests.contracts.banks import APPLIANCE, still_bank, with_series, with_session
from tests.metrics.measure import measure
from tests.outcomes.days import play


def two_cars(*, second_asks: float) -> ScenarioBank:
    """A car that stays two hours and asks for 5.6 kWh, and another one, later, for one hour."""
    bank = with_session(still_bank(rows=4), first=24, rows=2, arrival=20.0, target=25.6)
    return with_session(bank, first=27, rows=1, arrival=10.0, target=second_asks)


def test_half_of_the_cars_leave_with_what_they_asked_for() -> None:
    bank = two_cars(second_asks=15.6)
    trace = play(bank, [(0.0, 7.0), (0.0, 0.0), (0.0, 0.0), (0.0, 3.5)])  # the second one gets half

    assert measure("departures_met", trace, bank) == [0.5]
    assert measure("service_kwh", trace, bank) == pytest.approx([42 * 2.8])
    assert measure("served", trace, bank) == pytest.approx([1 - 2.8 / 11.2])


def test_an_impossible_departure_blames_nobody() -> None:
    bank = two_cars(second_asks=30.0)  # and in an hour it can only get 5.6 of the 20
    trace = play(bank, [(0.0, 7.0), (0.0, 0.0), (0.0, 0.0), (0.0, 7.0)])

    assert measure("departures_met", trace, bank) == [1.0]
    assert measure("service_kwh", trace, bank) == pytest.approx([0.0], abs=1e-9)
    assert measure("served", trace, bank) == pytest.approx([1.0])
    assert measure("impossible_kwh", trace, bank) == pytest.approx([42 * 14.4])


def test_what_an_impossible_departure_could_have_had_is_still_missed() -> None:
    bank = two_cars(second_asks=30.0)
    trace = play(bank, [(0.0, 7.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])

    assert measure("departures_met", trace, bank) == [1.0]
    assert measure("service_kwh", trace, bank) == pytest.approx([42 * 5.6])


def test_ten_watt_hours_are_not_a_failure() -> None:
    bank = with_session(still_bank(rows=1), first=24, rows=1, arrival=20.0, target=25.6)

    met, missed = (measure("departures_met", play(bank, [(0.0, 7 - lack / 0.8)]), bank) for lack in (0.009, 0.011))

    assert (met, missed) == ([1.0], [0.0])


def test_appliances_count_like_cars() -> None:
    bank = with_session(still_bank(rows=1), first=24, rows=1, arrival=0.0, target=1.0, where=(0, 0, APPLIANCE))
    trace = play(bank, [(0.0, 0.0)])

    assert measure("departures_met", trace, bank) == [0.0]
    assert measure("service_kwh", trace, bank) == pytest.approx([168.0])
    assert measure("served", trace, bank) == [0.0]


def test_without_cars_or_demand_there_is_nothing_to_serve() -> None:
    bank = still_bank(rows=2)
    trace = play(bank, [(0.0, 0.0)] * 2)

    assert np.isnan(measure("departures_met", trace, bank)).all()
    assert np.isnan(measure("served", trace, bank)).all()
    assert measure("service_kwh", trace, bank) == [0.0]
    assert measure("impossible_kwh", trace, bank) == [0.0]


def test_the_demand_of_a_power_cut_is_not_served() -> None:
    bank = with_series(still_bank(rows=2), load_kw=2.0, grid_up=np.arange(50)[:, None] != 24)
    trace = play(bank, [(-0.5, 0.0), (0.0, 0.0)])

    assert measure("service_kwh", trace, bank) == pytest.approx([84 * 1.5])
    assert measure("served", trace, bank) == pytest.approx([2.5 / 4])
