"""The stays of the cars worked out apart: report after report, with plain dates and without any code of the program."""

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from energypilot.config import data_folder

HOUR, YEAR = timedelta(hours=1), timedelta(weeks=52)
EFFICIENCY = 0.95


@dataclass(frozen=True)
class User:
    power_kw: float | None  # of the charger that the source says; nobody knows that of a few
    capacity_kwh: float | None
    reports: list[tuple[datetime, datetime, float]]  # when it came and left, and what the charger counted


@dataclass(frozen=True)
class Stay:
    first: int  # row of the year of the homes, whose row 1 begins a 1st of August
    rows: int
    arrival_kwh: float
    target_kwh: float


def read_users() -> dict[str, User]:
    """Every user of the source, by name."""
    folder = data_folder() / "norway-sessions"
    with (folder / "Dataset2_user_predictions.csv").open(encoding="utf-8") as file:
        users = {
            row["user_id"]: User(_number(row["charging_power"]), _number(row["battery_capacity"]), [])
            for row in csv.DictReader(file, delimiter=";")
        }
    with (folder / "Dataset1_charging_reports.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter=";"):
            energy = _number(row["energy_session"])
            if row["user_id"] in users and row["plugout_time"] != "NA" and energy is not None:
                came, left = (datetime.fromisoformat(row[name]) for name in ("plugin_time", "plugout_time"))
                users[row["user_id"]].reports.append((came, left, energy))
    return users


def _number(text: str) -> float | None:
    return None if text == "NA" else float(text.replace(",", "."))


def stays(user: User, *, as_the_study: bool = False) -> list[Stay]:
    """Those of one year, which begins with the first Monday from the 1st of August on.

    The days after the last report have those of the year before. The study that chose these data began with a Sunday, and
    when a user had reports of two years, it mixed them.
    """
    start = min(came for came, _, _ in user.reports).replace(hour=0, minute=0, second=0)
    while (start.month, start.day) != (8, 1):
        start += timedelta(days=1)
    while start.weekday() != (6 if as_the_study else 0):
        start += timedelta(days=1)

    last_report = max(came for came, _, _ in user.reports).date()
    whole: list[tuple[int, int, float]] = []
    for came, left, energy in user.reports:
        later = YEAR if came < start else timedelta()
        if came < start and (came + later).date() <= last_report and not as_the_study:
            continue
        first, last = -((start - came - later) // HOUR), (left + later - start) // HOUR
        if came + later < start + YEAR and first < last < 8760:
            whole.append((1 + first, last - first, energy))
    kept: list[tuple[int, int, float]] = []
    for first, rows, energy in sorted(whole):
        if not kept or first > kept[-1][0] + kept[-1][1]:  # at least a free row between two of them
            kept.append((first, rows, energy))

    assert user.capacity_kwh is not None
    target, least = 0.8 * user.capacity_kwh, 0.05 * user.capacity_kwh
    return [Stay(first, rows, max(target - EFFICIENCY * energy, least), target) for first, rows, energy in kept]


def impossible(found: Sequence[Stay], power_kw: float) -> int:
    """How many could not get what they want even charging all the time."""
    return sum(stay.arrival_kwh + stay.rows * power_kw * EFFICIENCY < stay.target_kwh - 1e-6 for stay in found)
