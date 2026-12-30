"""``history``: a part of the last day and a part of the mean of the days that were seen, hour by hour."""

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats
from tests.contracts.banks import still_bank, with_series
from tests.forecasting.pieces import DAY, FIRST, check_it_is_causal, check_it_reads_the_meters, dated, forecaster


def told(days_seen: int, hour: int, horizon: int = DAY) -> tuple[Floats, Floats]:
    """Demand and sun that it says when that many whole days and some hours have been measured."""
    outlook = forecaster("history", dated(days=12)).outlook(FIRST, np.array([days_seen * DAY + hour]), horizon)
    return outlook.load_kw[0, 0], outlook.pv_kw[0, 0] - 1e4


def test_it_mixes_the_last_day_with_the_mean_of_seven() -> None:
    load, sun = told(days_seen=9, hour=6)

    # The hours from 6 to 23 were last measured on the day 8, and those from 0 to 5, on the day 9.
    assert load[0] == pytest.approx(0.3 * 806 + 0.7 * 506)  # the mean of the days 2 to 8
    assert load[17] == pytest.approx(0.3 * 823 + 0.7 * 523)
    assert load[18] == pytest.approx(0.3 * 900 + 0.7 * 600)  # and of the days 3 to 9
    assert load[23] == pytest.approx(0.3 * 905 + 0.7 * 605)
    assert sun[0] == pytest.approx(0.5 * 806 + 0.5 * 506)
    assert sun[23] == pytest.approx(0.5 * 905 + 0.5 * 605)


@pytest.mark.parametrize(("days_seen", "mean"), [(1, 0), (2, 50), (3, 100), (7, 300), (8, 400)])
def test_the_mean_grows_with_the_days_that_there_are(days_seen: int, mean: float) -> None:
    load, _ = told(days_seen, hour=0)

    last = 100 * (days_seen - 1)
    assert load == pytest.approx(0.3 * last + 0.7 * mean + np.arange(24))


def test_the_second_day_is_like_the_first_one() -> None:
    load, sun = told(days_seen=5, hour=13, horizon=2 * DAY)

    assert (load[DAY:] == load[:DAY]).all()
    assert (sun[DAY:] == sun[:DAY]).all()


def test_with_quarters_of_an_hour_a_day_has_96() -> None:
    quarter = np.arange(5 * 96)
    bank = with_series(still_bank(rows=3 * 96, step_hours=0.25), load_kw=1.0 * (quarter % 96)[:, None])

    outlook = forecaster("history", bank).outlook(FIRST, np.array([200]), 100)

    assert outlook.load_kw[0, 0] == pytest.approx((200 + np.arange(100)) % 96)


def test_it_is_causal() -> None:
    check_it_is_causal("history")


def test_it_reads_what_the_meters_said(monkeypatch: pytest.MonkeyPatch) -> None:
    check_it_reads_the_meters("history", monkeypatch)
