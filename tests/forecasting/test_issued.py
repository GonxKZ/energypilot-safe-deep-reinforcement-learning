"""``issued``: the demand of ``history`` and the solar forecast that was issued the day before."""

import numpy as np
import pytest

from tests.contracts.banks import with_series
from tests.forecasting.pieces import DAY, FIRST, check_it_is_causal, check_it_reads_the_meters, dated, forecaster

ISSUED = np.arange(14.0 * DAY)[:, None] + 5e4  # the number of its row


def told(row: int, horizon: int) -> list[float]:
    bank = with_series(dated(days=12), pv_issued_kw=ISSUED)
    return (forecaster("issued", bank).outlook(FIRST, np.array([row]), horizon).pv_kw[0, 0] - 5e4).tolist()


def test_the_sun_of_a_day_is_the_one_that_was_issued_for_each_hour() -> None:
    assert told(row=100, horizon=DAY) == list(range(100, 124))


def test_nobody_has_issued_yet_what_comes_after_one_day() -> None:
    assert told(row=100, horizon=2 * DAY + 3) == [*range(100, 124), *range(100, 124), 100, 101, 102]


def test_everything_else_is_as_in_history() -> None:
    bank, row = with_series(dated(days=12), pv_issued_kw=ISSUED), np.array([200])
    issued, history = (forecaster(name, bank).outlook(FIRST, row, 2 * DAY) for name in ("issued", "history"))

    assert (issued.load_kw == history.load_kw).all()
    for name in ("buy", "sell", "co2_kg", "plugged", "target_kwh", "departs"):
        assert (getattr(issued, name) == getattr(history, name)).all()


def test_it_is_causal() -> None:
    check_it_is_causal("issued")


def test_it_reads_what_the_meters_said(monkeypatch: pytest.MonkeyPatch) -> None:
    check_it_reads_the_meters("issued", monkeypatch, of="history", sun=False)
