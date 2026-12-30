"""From the dates of some stays to the rows of another year, and from there to the arrays of a bank."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from energypilot.scenarios._stays import Calendar, Device, laid, to_rows
from tests.contracts.banks import still_bank
from tests.contracts.check_banks import check_bank

# Its row 0 is the last hour of a Sunday. The row 1 begins the 1st of August, a Monday.
YEAR = Calendar(day_of_year=213, day_of_week=0, first_row=1, rows=8760)


def dates(*texts: str) -> Any:
    return np.array(texts, "datetime64[s]")


def placed(*stays: tuple[str, str], calendar: Calendar = YEAR) -> list[tuple[int, int, int]]:
    """Position in the list, first row and number of rows of those that fit."""
    kept, first, rows = to_rows(dates(*(a for a, _ in stays)), dates(*(b for _, b in stays)), calendar)
    return list(zip(kept.tolist(), first.tolist(), rows.tolist(), strict=True))


def test_a_stay_goes_from_its_first_whole_hour_to_its_last_one() -> None:
    """The 1st of August of 2022 was a Monday, like the first day of the calendar."""
    assert placed(("2022-08-01 17:20", "2022-08-02 07:50")) == [(0, 1 + 18, 13)]  # from 18:00 to 07:00
    assert placed(("2022-08-01 17:00", "2022-08-02 07:00")) == [(0, 1 + 17, 14)]


def test_by_quarters_it_loses_less() -> None:
    quarters = replace(YEAR, rows=8760 * 4, first_row=4, step_hours=0.25)

    assert placed(("2022-08-01 17:20", "2022-08-02 07:50"), calendar=quarters) == [(0, 4 + 17 * 4 + 2, 57)]  # 17:30 to 07:45


def test_a_stay_without_a_whole_hour_is_left_out() -> None:
    assert placed(("2022-08-01 17:20", "2022-08-01 18:59"), ("2022-08-01 20:00", "2022-08-01 21:00")) == [(1, 21, 1)]


def test_the_day_of_the_week_and_the_season_are_kept() -> None:
    """In 2019 the 1st of August was a Thursday, so the year begins with the next Monday, the 5th."""
    thursday = ("2019-08-01 18:00", "2019-08-01 20:00")
    monday, sunday = ("2019-08-05 18:00", "2019-08-05 20:00"), ("2019-08-11 18:00", "2019-08-11 20:00")

    assert placed(thursday, monday, sunday) == [
        (1, 1 + 18, 2),
        (2, 1 + 6 * 24 + 18, 2),
        (0, 1 + (51 * 7 + 3) * 24 + 18, 2),  # what happened before goes to the end, 52 weeks later: a Thursday too
    ]


def test_what_comes_after_one_year_is_left_out() -> None:
    """The first day here is the 1st of January of 2020, so the year goes from August of 2020 to July of 2021."""
    kept = placed(
        ("2020-01-01 10:00", "2020-01-01 12:00"),
        ("2020-08-03 10:00", "2020-08-03 12:00"),  # the first Monday
        ("2021-08-01 10:00", "2021-08-01 12:00"),
        ("2021-08-02 10:00", "2021-08-02 12:00"),  # 52 weeks later
    )

    assert [position for position, _, _ in kept] == [1, 2]


def test_what_happened_before_only_fills_the_days_of_which_the_year_says_nothing() -> None:
    """If it were always used, a car with two years of reports would come in some months twice as often as it did."""
    kept = placed(
        ("2022-05-10 10:00", "2022-05-10 12:00"),  # 52 weeks later there are still reports
        ("2022-06-02 18:00", "2022-06-02 20:00"),  # that day too
        ("2022-06-03 09:00", "2022-06-03 11:00"),  # and from here on there are none
        ("2022-08-01 10:00", "2022-08-01 12:00"),
        ("2023-06-01 10:00", "2023-06-01 12:00"),  # the last one
    )

    assert [position for position, _, _ in kept] == [3, 4, 2]


def test_reports_that_end_before_august_are_all_used() -> None:
    kept = placed(("2021-10-04 10:00", "2021-10-04 12:00"), ("2022-07-25 10:00", "2022-07-25 12:00"))

    assert kept == [(0, 1 + 63 * 24 + 10, 2), (1, 1 + 51 * 7 * 24 + 10, 2)]


def test_between_two_stays_there_is_a_free_row() -> None:
    kept = placed(
        ("2022-08-01 10:00", "2022-08-01 12:00"),
        ("2022-08-01 12:00", "2022-08-01 14:00"),  # it would touch the one before
        ("2022-08-01 13:00", "2022-08-01 15:00"),
        ("2022-08-01 14:30", "2022-08-01 18:00"),  # it would be there at once
    )

    assert kept == [(0, 11, 2), (2, 14, 2)]


@given(st.lists(st.tuples(st.integers(0, 3 * 365 * 24 * 60), st.integers(0, 5 * 24 * 60)), min_size=1, max_size=60))
def test_whatever_happened_the_rows_are_in_order_and_inside_the_year(stays: list[tuple[int, int]]) -> None:
    begin = np.datetime64("2019-03-07T00:00", "s") + np.array([minute for minute, _ in stays]) * np.timedelta64(60, "s")
    end = begin + np.array([minutes for _, minutes in stays]) * np.timedelta64(60, "s")

    kept, first, rows = to_rows(begin, end, YEAR)

    assert (rows >= 1).all()
    assert (rows <= (end - begin)[kept] / np.timedelta64(3600, "s")).all()
    assert (first >= 1).all()
    assert (first + rows <= 8760).all()
    assert (first[1:] > first[:-1] + rows[:-1]).all()
    week = (begin[kept] - np.datetime64("1970-01-05T00:00", "s")) / np.timedelta64(3600, "s") % 168  # since a Monday
    assert np.array_equal((first - 1) % 168, np.ceil(week) % 168)


def device(**changes: Any) -> Device:
    """Two stays: from the row 30 to the 39, for 10 of its 20 kWh, and in the row 50, for more than it can take."""
    usual = Device(
        name="one",
        capacity_kwh=20.0,
        import_kw=4.0,
        export_kw=1.0,
        least_kw=1.4,
        efficiency=0.5,
        first=np.array([30, 50]),
        rows=np.array([10, 1]),
        arrival_kwh=np.array([2.0, 6.0]),
        target_kwh=np.array([10.0, 16.0]),
    )
    return replace(usual, **changes)


def lay(*homes: tuple[Device, ...], start: int = 0, first_row: int = 24, last_row: int = 72) -> Any:
    kind = ("car", "appliance")[: len(homes[0])]
    return laid(
        [homes],
        kind=kind,
        start=np.array([start]),
        first_row=np.array([first_row]),
        last_row=np.array([last_row]),
        rows=96,
        step_hours=1.0,
    )


def test_a_stay_says_what_the_device_brings_wants_and_can_get() -> None:
    sessions = lay((device(),))

    assert np.flatnonzero(sessions.plugged[0, :, 0, 0]).tolist() == [*range(30, 40), 50]
    assert np.flatnonzero(sessions.departs[0, :, 0, 0]).tolist() == [39, 50]
    assert sessions.arrival_kwh[0, [30, 50], 0, 0].tolist() == [2.0, 6.0]
    assert np.isfinite(sessions.arrival_kwh).sum() == 2
    assert sessions.declared_rows[0, 28:42, 0, 0].tolist() == [0, 0, *range(10, 0, -1), 0, 0]
    assert sessions.target_kwh[0, [29, 30, 39, 40, 50], 0, 0].tolist() == [0.0, 10.0, 10.0, 0.0, 16.0]
    # Ten hours at 4 kW and half of it lost are 20 kWh, and only 18 fit. In one hour it gets 2.
    assert sessions.reachable_kwh[0, [30, 39, 50], 0, 0].tolist() == [20.0, 20.0, 8.0]


def test_every_device_keeps_its_place() -> None:
    small = device(capacity_kwh=5.0, target_kwh=np.array([5.0, 5.0]), arrival_kwh=np.array([1.0, 1.0]))
    big = device(import_kw=9.0)

    sessions = lay((small, big), (big, small))

    assert sessions.kind == ("car", "appliance")
    assert sessions.capacity_kwh[0].tolist() == [[5.0, 20.0], [20.0, 5.0]]
    assert sessions.import_kw[0].tolist() == [[4.0, 9.0], [9.0, 4.0]]
    assert (sessions.export_kw == 1.0).all()
    assert (sessions.least_kw == 1.4).all()
    assert (sessions.efficiency == 0.5).all()
    assert sessions.target_kwh[0, 30].tolist() == [[5.0, 10.0], [10.0, 5.0]]


@pytest.mark.parametrize(
    ("start", "first_row", "last_row", "comes"),
    [
        pytest.param(0, 30, 51, [30, 50], id="both fit just"),
        pytest.param(0, 31, 51, [50], id="one was there before the first decision"),
        pytest.param(0, 30, 50, [30], id="one leaves after the last decision"),
        pytest.param(0, 30, 39, [], id="the long one leaves after the last decision"),
        pytest.param(6, 24, 45, [24, 44], id="the bank begins later than the year"),
        pytest.param(1000, 24, 72, [], id="another time of the year"),
    ],
)
def test_only_what_fits_whole_between_the_first_and_the_last_decision(
    start: int, first_row: int, last_row: int, comes: list[int]
) -> None:
    sessions = lay((device(),), start=start, first_row=first_row, last_row=last_row)

    assert np.flatnonzero(np.isfinite(sessions.arrival_kwh[0, :, 0, 0])).tolist() == comes
    assert sessions.departs.sum() == len(comes)


@given(st.lists(st.tuples(st.integers(1, 9), st.integers(1, 30), st.floats(0, 20), st.floats(0, 20)), max_size=12))
def test_whatever_comes_it_is_a_valid_bank(stays: list[tuple[int, int, float, float]]) -> None:
    free, first = 0, list[int]()
    for gap, rows, _, _ in stays:
        first.append(free + gap)
        free = first[-1] + rows
    one = device(
        first=np.array(first, np.int64),
        rows=np.array([rows for _, rows, _, _ in stays], np.int64),
        arrival_kwh=np.array([brought for *_, brought, _ in stays]),
        target_kwh=np.array([wanted for *_, wanted in stays]),
    )

    sessions = lay((one, one))

    check_bank(replace(still_bank(rows=48), devices=sessions))


def test_a_device_that_never_comes_leaves_no_trace_but_its_size() -> None:
    sessions = lay((device().unplugged(),))

    assert not sessions.plugged.any()
    assert not sessions.target_kwh.any()
    assert np.isnan(sessions.arrival_kwh).all()
    assert sessions.capacity_kwh[0, 0, 0] == 20.0
