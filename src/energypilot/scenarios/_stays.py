"""From the dates when something was plugged in to the rows of a bank, and from those rows to its arrays."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.scenario import DeviceSessions

type Dates = NDArray[np.datetime64[Any]]

WEEKS = np.timedelta64(52 * 7, "D")  # almost a year, and whole weeks, so that a Monday is still a Monday


@dataclass(frozen=True, slots=True, kw_only=True)
class Calendar:
    """The year of a bank, which is not the one when things happened."""

    day_of_year: int  # of its first whole day
    day_of_week: int  # of that day; Monday is 0
    first_row: int  # where that day begins
    rows: int  # in the whole year
    step_hours: float = 1.0


def to_rows(begins: Dates, ends: Dates, calendar: Calendar) -> tuple[Ints, Ints, Ints]:
    """Which stays fit in the calendar, in order, and the first row and the number of rows of each one.

    They keep their season and their day of the week. Only whole rows count, and there is a free one between two stays, so
    that nobody takes them for the same. What happened before the year begins goes to its end, but only to the days after
    the last report. With two years at once, a car would come more often than it did.
    """
    start = np.datetime64(_start(begins.min().astype("datetime64[D]").item(), calendar))
    before, silence = begins < start, begins.max().astype("datetime64[D]") + np.timedelta64(1, "D") - start
    came, left = begins - start + before * WEEKS, ends - start + before * WEEKS
    row = np.timedelta64(round(3600 * calendar.step_hours), "s")
    first, last = np.ceil(came / row).astype(np.int64), np.floor(left / row).astype(np.int64)
    fits = (came < WEEKS) & (~before | (came >= silence)) & (last > first) & (calendar.first_row + last <= calendar.rows)
    kept, free = list[int](), 0
    for i in sorted(np.flatnonzero(fits).tolist(), key=first.__getitem__):
        if first[i] >= free:
            kept.append(i)
            free = last[i] + 1
    chosen = np.array(kept, np.int64)
    return chosen, calendar.first_row + first[chosen], (last - first)[chosen]


def _start(since: date, calendar: Calendar) -> date:
    """The day that will be the first of the calendar: the next one of its season that is the same day of the week."""
    first = since + timedelta(days=(calendar.day_of_year - since.timetuple().tm_yday) % 365)
    return first + timedelta(days=(calendar.day_of_week - first.weekday()) % 7)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Device:
    """Something that comes from time to time and wants to leave with more energy. Its rows are those of a calendar."""

    name: str  # that of its user, or its own. It belongs to a split
    capacity_kwh: float
    import_kw: float
    export_kw: float = 0.0
    least_kw: float = 0.0
    efficiency: float = 1.0
    first: Ints  # [S] first row of each stay
    rows: Ints  # [S]
    arrival_kwh: Floats  # [S] what it brings
    target_kwh: Floats  # [S] what it wants to have when it leaves

    def unplugged(self) -> Self:
        """The same one, but it never comes."""
        none, nothing = np.zeros(0, np.int64), np.zeros(0)
        return replace(self, first=none, rows=none, arrival_kwh=nothing, target_kwh=nothing)


def laid(
    devices: Sequence[Sequence[Sequence[Device]]],  # [G][B][D]
    *,
    kind: tuple[str, ...],  # [D]
    start: Ints,  # [G] row of the calendar with which each scenario begins
    first_row: Ints,  # [G]
    last_row: Ints,  # [G]
    rows: int,
    step_hours: float,
) -> DeviceSessions:
    """The arrays of a bank, with the stays that fit whole between the first and the last decision of each scenario.

    Nobody could answer for the others: part of what they need would be given before or after what is decided.
    """
    sizes = (len(devices), len(devices[0]), len(kind))
    flat = [((g, b, d), one) for g, homes in enumerate(devices) for b, home in enumerate(homes) for d, one in enumerate(home)]

    def of_each(name: str) -> Floats:
        return np.array([getattr(one, name) for _, one in flat], np.float64).reshape(sizes)

    capacity, power, efficiency = of_each("capacity_kwh"), of_each("import_kw"), of_each("efficiency")
    whole = [(one.first - start[g] >= first_row[g]) & (one.first - start[g] + one.rows <= last_row[g]) for (g, _, _), one in flat]
    stays = [int(inside.sum()) for inside in whole]
    g, b, d = np.repeat(np.array([place for place, _ in flat], np.int64), stays, axis=0).T

    def of_every_stay(name: str) -> NDArray[Any]:
        return np.concatenate([getattr(one, name)[inside] for (_, one), inside in zip(flat, whole, strict=True)])

    first, stayed = of_every_stay("first") - start[g], of_every_stay("rows")
    arrival, target = of_every_stay("arrival_kwh"), of_every_stay("target_kwh")
    flat_out = arrival + stayed * step_hours * (power * efficiency)[g, b, d]

    # One entry for each row of each stay: which stay it is, and how many rows are gone since it began.
    stay = np.repeat(np.arange(first.size), stayed)
    gone = np.arange(stay.size) - np.repeat(np.cumsum(stayed) - stayed, stayed)
    here = g[stay], first[stay] + gone, b[stay], d[stay]

    def fill(empty: Any, values: Any, where: tuple[Ints, ...] = here) -> NDArray[Any]:
        array = np.full((sizes[0], rows, *sizes[1:]), empty)
        array[where] = values
        return array

    return DeviceSessions(
        kind=kind,
        capacity_kwh=capacity,
        import_kw=power,
        export_kw=of_each("export_kw"),
        least_kw=of_each("least_kw"),
        efficiency=efficiency,
        plugged=fill(False, True),
        arrival_kwh=fill(np.nan, arrival, (g, first, b, d)),
        target_kwh=fill(0.0, target[stay]),
        reachable_kwh=fill(0.0, np.minimum(flat_out, capacity[g, b, d])[stay]),
        declared_rows=fill(0, (stayed[stay] - gone)),
        departs=fill(False, True, (g, first + stayed - 1, b, d)),
    )
