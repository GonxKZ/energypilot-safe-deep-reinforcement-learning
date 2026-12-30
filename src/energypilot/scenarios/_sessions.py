"""Real cars of Norwegian homes: when somebody plugged them in, and how much energy they took."""

from collections.abc import Sequence

import numpy as np
import polars as pl

from energypilot.scenarios._stays import Calendar, Device, to_rows
from energypilot.sources import norway_sessions

MOST_KW, LEAST_KW = 7.4, 1.4  # of a charger of one phase: 32 A, and the 6 A without which no car charges
EFFICIENCY = 0.95
WANTED, LEAST_BROUGHT = 0.8, 0.05  # of the capacity: what every car wants to leave with, and the least that one brings


def cars(users: Sequence[str], calendar: Calendar, *, export_kw: float = 0.0) -> list[Device]:
    """The cars of ``users`` during a year, without those whose power and capacity are not known.

    Nobody measured how full they came. It is what they lacked to leave with ``WANTED``, after the energy that they took.
    """
    sizes = _read("Dataset2_user_predictions.csv", "charging_power", "battery_capacity").drop_nulls()
    known = {user: (power, capacity) for user, power, capacity in sizes.iter_rows()}
    reports = (
        _read("Dataset1_charging_reports.csv", "plugin_time", "plugout_time", "energy_session")
        .drop_nulls()
        .with_columns(pl.col("plugin_time", "plugout_time").str.to_datetime())
        .partition_by("user_id", as_dict=True)
    )
    return [_car(user, *known[user], reports[user,], calendar, export_kw) for user in users if user in known]


def _car(user: str, power_kw: float, capacity: float, log: pl.DataFrame, calendar: Calendar, export_kw: float) -> Device:
    kept, first, rows = to_rows(log["plugin_time"].to_numpy(), log["plugout_time"].to_numpy(), calendar)
    took = log["energy_session"].to_numpy()[kept] * EFFICIENCY
    charger_kw = min(power_kw, MOST_KW)
    return Device(
        name=user,
        capacity_kwh=capacity,
        import_kw=charger_kw,
        export_kw=min(export_kw, charger_kw),
        least_kw=LEAST_KW,
        efficiency=EFFICIENCY,
        first=first,
        rows=rows,
        arrival_kwh=np.maximum(WANTED * capacity - took, LEAST_BROUGHT * capacity),
        target_kwh=np.full(rows.shape, WANTED * capacity),
    )


def _read(path: str, *columns: str) -> pl.DataFrame:
    """The user and some columns of a file with ; between its columns, decimal commas and NA in the holes."""
    text = norway_sessions.SOURCE.read(path)
    return pl.read_csv(text, separator=";", decimal_comma=True, null_values="NA", columns=["user_id", *columns])
