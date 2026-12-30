"""``flat``: no forecast at all, only the last measurement repeated."""

import numpy as np
import pytest

from tests.contracts.banks import with_series, with_session
from tests.forecasting.pieces import DAY, FIRST, check_it_is_causal, check_it_reads_the_meters, dated, forecaster


def test_it_repeats_the_last_thing_that_was_measured() -> None:
    told = forecaster("flat", dated(days=5)).outlook(FIRST, np.array([3 * DAY + 14]), 2 * DAY)

    assert told.load_kw[0, 0].tolist() == [313.0] * 48  # the one of the hour before
    assert told.pv_kw[0, 0].tolist() == [10313.0] * 48
    assert told.co2_kg[0].tolist() == [20313.0] * 48


def test_what_is_public_needs_no_forecast() -> None:
    """Published prices, and the stay that somebody declared."""
    bank = with_session(with_series(dated(days=5), announced_rows=10), first=80, rows=9, arrival=5.0, target=20.0)

    told = forecaster("flat", bank).outlook(FIRST, np.array([82]), DAY)

    assert (told.buy[0] - 3e4).tolist() == [*range(310, 320), *range(220, 224), *range(300, 310)]
    assert told.plugged[0, 0, 0].tolist() == [True] * 7 + [False] * 17
    assert np.flatnonzero(told.departs[0, 0, 0]).tolist() == [6]


def test_it_is_causal() -> None:
    check_it_is_causal("flat")


def test_it_reads_what_the_meters_said(monkeypatch: pytest.MonkeyPatch) -> None:
    check_it_reads_the_meters("flat", monkeypatch)
