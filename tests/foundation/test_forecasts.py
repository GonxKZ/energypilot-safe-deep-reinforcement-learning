"""What the two first forecasts say about tomorrow. The value of every series is the number of its row."""

from dataclasses import replace
from itertools import chain

import numpy as np
import pytest

from energypilot.contracts.control import Forecaster, ForecasterFactory
from energypilot.contracts.scenario import Faults, ScenarioBank
from energypilot.registry import Choice
from tests.contracts.banks import still_bank, with_series, with_session

NOW, DAY = np.array([30]), 24
FIRST = np.array([0])


def forecaster(name: str, bank: ScenarioBank) -> Forecaster:
    factory: ForecasterFactory = Choice(name=name).make("energypilot.forecasting")
    return factory(bank)


def numbered(announced: int = 24) -> ScenarioBank:
    """Three days, 72 rows. Row 30 is six in the morning of the second one."""
    row = np.arange(72.0)
    bank = with_series(still_bank(), buy=row, sell=row - 100, co2_kg=row + 200, announced_rows=announced)
    return with_series(bank, load_kw=row[:, None] + 300, pv_kw=row[:, None] + 400)


def rows(*spans: tuple[int, int]) -> list[float]:
    return [float(row) for row in chain(*(range(*span) for span in spans))]


def test_only_one_of_them_sees_the_future() -> None:
    assert forecaster("persistence", numbered()).causal
    assert not forecaster("perfect", numbered()).causal


def test_persistence_repeats_the_last_day_that_was_measured() -> None:
    seen = forecaster("persistence", numbered()).outlook(FIRST, NOW, 60)

    yesterday = rows((6, 30), (6, 30), (6, 18))  # not even the row that is being decided has been measured
    assert (seen.load_kw[0, 0] - 300).tolist() == yesterday
    assert (seen.pv_kw[0, 0] - 400).tolist() == yesterday
    assert (seen.co2_kg[0] - 200).tolist() == yesterday


@pytest.mark.parametrize(
    ("announced", "expected"),
    [
        pytest.param(1, rows((30, 31), (7, 30), (30, 31), (7, 30)), id="only the price of the present row"),
        pytest.param(12, rows((30, 42), (18, 30), (30, 42), (18, 30)), id="until midnight"),
        pytest.param(35, rows((30, 65), (41, 54)), id="also tomorrow"),
        pytest.param(60, rows((30, 72), (48, 54)), id="more than the bank keeps"),
    ],
)
def test_after_the_last_public_price_comes_that_of_the_day_before(announced: int, expected: list[float]) -> None:
    seen = forecaster("persistence", numbered(announced)).outlook(FIRST, NOW, 48)

    assert seen.buy[0].tolist() == expected
    assert (seen.sell[0] + 100).tolist() == expected


def test_a_causal_forecast_knows_the_declared_stay_and_no_other() -> None:
    bank = with_session(numbered(), first=28, rows=10, arrival=5.0, target=20.0, declared=6)
    bank = with_session(bank, first=40, rows=5, arrival=8.0, target=30.0)

    seen = forecaster("persistence", bank).outlook(FIRST, NOW, 24)

    assert np.flatnonzero(seen.plugged[0, 0, 0]).tolist() == [0, 1, 2, 3]  # two of the six rows are gone
    assert np.flatnonzero(seen.departs[0, 0, 0]).tolist() == [3]
    assert seen.target_kwh[0, 0, 0, :5].tolist() == [20.0] * 4 + [0.0]
    assert np.isnan(seen.arrival_kwh).all()
    assert not seen.plugged[0, 0, 1].any()


def test_a_car_that_stays_longer_than_it_said_is_about_to_leave() -> None:
    bank = with_session(numbered(), first=26, rows=10, arrival=5.0, target=20.0, declared=2)

    seen = forecaster("persistence", bank).outlook(FIRST, NOW, 24)

    assert np.flatnonzero(seen.plugged[0, 0, 0]).tolist() == np.flatnonzero(seen.departs[0, 0, 0]).tolist() == [0]


def test_perfect_tells_what_will_happen() -> None:
    bank = with_session(numbered(announced=1), first=28, rows=10, arrival=5.0, target=20.0, declared=6)
    bank = with_session(bank, first=40, rows=5, arrival=8.0, target=30.0)

    seen = forecaster("perfect", bank).outlook(FIRST, NOW, 24)

    assert seen.buy[0].tolist() == (seen.sell[0] + 100).tolist() == (seen.co2_kg[0] - 200).tolist() == rows((30, 54))
    assert (seen.load_kw[0, 0] - 300).tolist() == (seen.pv_kw[0, 0] - 400).tolist() == rows((30, 54))
    assert np.flatnonzero(seen.plugged[0, 0, 0]).tolist() == [*range(8), *range(10, 15)]
    assert np.flatnonzero(seen.departs[0, 0, 0]).tolist() == [7, 14]
    assert seen.arrival_kwh[0, 0, 0, 10] == 8.0
    assert np.isfinite(seen.arrival_kwh).sum() == 1
    assert seen.target_kwh[0, 0, 0].tolist() == [20.0] * 8 + [0.0] * 2 + [30.0] * 5 + [0.0] * 9


def test_the_session_of_the_present_row_is_not_an_arrival_to_come() -> None:
    bank = with_session(numbered(), first=30, rows=4, arrival=5.0, target=20.0)

    seen = forecaster("perfect", bank).outlook(FIRST, NOW, 24)

    assert seen.plugged[0, 0, 0, 0]
    assert np.isnan(seen.arrival_kwh).all()


def test_after_the_end_of_the_bank_its_last_day_is_repeated_without_the_cars() -> None:
    bank = with_session(numbered(), first=66, rows=4, arrival=8.0, target=30.0)

    seen = forecaster("perfect", bank).outlook(FIRST, NOW, 70)

    assert (seen.load_kw[0, 0] - 300).tolist() == seen.buy[0].tolist() == rows((30, 72), (48, 72), (48, 52))
    assert np.flatnonzero(seen.plugged[0, 0, 0]).tolist() == [36, 37, 38, 39]


@pytest.mark.parametrize("name", ["persistence", "perfect"])
def test_every_copy_gets_the_forecast_of_its_own_row(name: str) -> None:
    bank = with_series(still_bank(scenarios=2), load_kw=np.arange(144.0).reshape(2, 72, 1))
    forecast = forecaster(name, bank)
    scenario, row = np.array([1, 0, 1]), np.array([24, 47, 30])

    together = forecast.outlook(scenario, row, DAY).load_kw

    assert together.shape == (3, 1, DAY)
    for n in range(3):
        alone = forecast.outlook(scenario[n : n + 1], row[n : n + 1], DAY).load_kw
        np.testing.assert_array_equal(together[n], alone[0])


def test_a_bank_with_faults_is_refused() -> None:
    bank = numbered()
    nothing, never = np.zeros((1, 72, 1)), np.zeros((1, 72, 1), np.bool_)
    faults = Faults(
        meter_lost=never,
        meter_frozen=never,
        order_held=never,
        order_delay=nothing.astype(np.int64),
        battery_out=never,
        price_bias=np.ones((1, 72)),
    )

    with pytest.raises(ValueError, match="faults"):
        forecaster("persistence", replace(bank, faults=faults))
