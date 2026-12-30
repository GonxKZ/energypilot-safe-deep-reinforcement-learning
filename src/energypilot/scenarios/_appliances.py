"""Washing machines and dishwashers of Portuguese homes: how much each cycle takes, which was measured, and when it may run."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from energypilot.scenarios._stays import Calendar, Device, to_rows
from energypilot.sources import pt_rec_30

MEASURED = "measured_candidate_variant"  # what the source calls the cycles that come from a real meter
BEGINS, STEP_MINUTES = datetime(2023, 1, 1, tzinfo=UTC), 15


def appliances(members: Sequence[str], year: int, calendar: Calendar, *, scale: float = 1.0) -> list[Device]:
    """The appliances of ``members`` with the measured cycles that they ran in ``year``. Those that have none are left out.

    A cycle is an amount of energy before a deadline, as fast as its highest quarter of an hour. ``scale`` multiplies its
    energy and its power, so it still takes the same time.
    """
    homes = json.loads(pt_rec_30.SOURCE.read("schema.json"))["buildings"]
    offered = [(name, files) for member in members for name, files in homes[member]["deferrable_appliances"].items()]
    cycles = [(name, _cycles(files, year)) for name, files in offered]
    return [_appliance(name, ran, calendar, scale) for name, ran in cycles if not ran.is_empty()]


def _cycles(files: dict[str, Any], year: int) -> pl.DataFrame:
    """One row for each measured cycle of the year: its energy, its power and between which local times it has to run."""
    profiles = _read(files["cycle_profiles_file"]).filter(pl.col("program") == MEASURED)
    schedule = _read(files["flexibility_schedule_file"]).filter(pl.col("year") == year)

    def local_time(step: pl.Expr) -> pl.Expr:
        instant = pl.lit(BEGINS) + pl.duration(minutes=STEP_MINUTES * step)
        return instant.dt.convert_time_zone("Europe/Lisbon").dt.replace_time_zone(None)

    return schedule.join(profiles, on="profile_id").select(
        begins=local_time(pl.col("earliest_start_time_step")),
        ends=local_time(pl.col("deadline_time_step") + 1),  # the last step in which it may run, this one included
        energy_kwh="total_energy_kwh",
        most_kw=pl.col("load_profile").str.json_decode(pl.List(pl.Float64)).list.max() * 60 / STEP_MINUTES,
    )


def _appliance(name: str, cycles: pl.DataFrame, calendar: Calendar, scale: float) -> Device:
    kept, first, rows = to_rows(cycles["begins"].to_numpy(), cycles["ends"].to_numpy(), calendar)
    energy = cycles["energy_kwh"].to_numpy() * scale
    return Device(
        name=name,
        capacity_kwh=energy.max(),
        import_kw=cycles["most_kw"].to_numpy().max() * scale,
        first=first,
        rows=rows,
        arrival_kwh=np.zeros(rows.shape),
        target_kwh=energy[kept],
    )


def _read(path: str) -> pl.DataFrame:
    return pl.read_parquet(pt_rec_30.SOURCE.read(path))
