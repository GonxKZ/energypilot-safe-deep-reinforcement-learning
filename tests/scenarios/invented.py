"""Files with the shape of the published ones and other numbers, to build the banks where nobody has downloaded anything.

Homes, users and appliances have their real names, because the splits use them. Whatever must not be read says ``WRONG``.
"""

import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from energypilot.scenarios._splits import Part, appliance_members, car_users
from energypilot.sources.base import Download, SourceFile

ROWS = 8760
WRONG = 1e6
PARTS: tuple[Part, ...] = ("train", "validation", "test")
BROKEN_HOMES = {12, 14, 15}
UNKNOWN_CARS = {"OSL_S_KT143", "OSL_T_12"}  # as in the published files, nobody knows the power or the size of these two
NOT_MEASURED = "DEF-M030-01"  # nor did a meter see the cycles of this one
MISSING = "DEF-M026-01"  # and this one does not exist: its member has only the second


def write(folder: Path) -> dict[str, Download]:
    """Fill a folder of data and give what each source would declare if these were its files."""
    writers = {"citylearn-2022": _homes, "norway-sessions": _cars, "pt-rec-30": _appliances}
    for seed, (name, writer) in enumerate(writers.items()):
        (folder / name).mkdir()
        writer(folder / name, np.random.default_rng(seed))
    return {name: _declared(name, folder / name) for name in writers}


def _declared(name: str, folder: Path) -> Download:
    files = tuple(
        SourceFile(
            path=str(path.relative_to(folder)),
            url=f"https://example.org/{name}",
            size=path.stat().st_size,
            sha256=sha256(path.read_bytes()).hexdigest(),
        )
        for path in folder.rglob("*")
        if path.is_file()
    )
    return Download(name=name, files=files, license="none", citation="nobody")


def _homes(folder: Path, rng: np.random.Generator) -> None:
    """The first row is the last hour of a Sunday, as in the published files."""
    day, hour = np.divmod(np.arange(ROWS) - 1, 24)
    sky = np.maximum(np.sin(np.pi * (hour - 6) / 12), 0.0) * rng.uniform(0.3, 1.0, 366)[day]
    roofs: dict[str, Any] = {}
    for number in range(1, 18):
        broken = number in BROKEN_HOMES
        roofs[f"Building_{number}"] = {"pv": {"attributes": {"nominal_power": 4.0 if number < 10 else 5.0}}}
        columns = {
            "hour": hour + 1,
            "day_type": day % 7 + 1,
            "indoor_dry_bulb_temperature": None,
            "non_shiftable_load": WRONG if broken else 0.2 + rng.gamma(1.5, 0.5, ROWS),
            "solar_generation": WRONG if broken else 900 * sky * rng.uniform(0.9, 1.0, ROWS),
        }
        pl.DataFrame(columns).write_csv(folder / f"Building_{number}.csv", float_precision=6)
    (folder / "schema.json").write_text(json.dumps({"buildings": roofs}))
    future = {f"outdoor_dry_bulb_temperature_predicted_{ahead}": WRONG for ahead in (1, 2, 3)}
    weather = pl.DataFrame({"outdoor_dry_bulb_temperature": rng.normal(15, 6, ROWS), **future})
    weather.write_csv(folder / "weather.csv", float_precision=6)
    carbon = pl.DataFrame({"carbon_intensity": rng.uniform(0.1, 0.3, ROWS)})
    carbon.write_csv(folder / "carbon_intensity.csv", float_precision=6)


def _cars(folder: Path, rng: np.random.Generator) -> None:
    """Every user plugs in on most evenings of some fourteen months, for a while or for the whole night."""
    users = [user for part in PARTS for user in car_users(part)]
    reports: list[dict[str, Any]] = []
    for user in users:
        first = datetime.fromisoformat("2019-01-01") + timedelta(days=int(rng.integers(0, 365)))
        for day in np.flatnonzero(rng.random(430) < 0.55).tolist():
            comes = first + timedelta(days=day, minutes=int(rng.integers(15 * 60, 22 * 60)))
            hours = float(rng.uniform(0.3, 14.0))
            leaves = comes + timedelta(minutes=round(60 * hours))
            left = rng.random() > 0.002  # nobody wrote when a few of them ended
            reports.append(
                {
                    "location": user.partition("_")[0],
                    "user_id": user,
                    "session_id": f"{user}_{day}",
                    "plugin_time": f"{comes:%Y-%m-%d %H:%M:%S}",
                    "plugout_time": f"{leaves:%Y-%m-%d %H:%M:%S}" if left else None,
                    "connection_time": hours if left else None,
                    "energy_session": float(rng.uniform(1.0, 30.0)),
                }
            )
    _write(pl.DataFrame(reports), folder / "Dataset1_charging_reports.csv")
    power, capacity = rng.uniform(2.5, 11.0, len(users)), 30 + 0.5 * rng.permutation(len(users))
    sizes = [
        {"user_id": user, "charging_power": None, "battery_capacity": None}
        if user in UNKNOWN_CARS
        else {"user_id": user, "charging_power": power[i], "battery_capacity": capacity[i]}
        for i, user in enumerate(users)
    ]
    _write(pl.DataFrame(sizes, infer_schema_length=None), folder / "Dataset2_user_predictions.csv")


def _write(table: pl.DataFrame, path: Path) -> None:
    table.write_csv(path, separator=";", decimal_comma=True, null_value="NA", float_precision=6)


def _appliances(folder: Path, rng: np.random.Generator) -> None:
    """Two for each member that has some, but for one of them."""
    buildings: dict[str, Any] = {}
    for member in sorted(name for part in PARTS for name in appliance_members(part)):
        files: dict[str, Any] = {}
        for name in sorted({f"DEF-M{member[-3:]}-0{number}" for number in (1, 2)} - {MISSING}):
            profiles, schedule = f"deferrables/{name}_profiles.parquet", f"deferrables/{name}_schedule.parquet"
            files[name] = {"cycle_profiles_file": profiles, "flexibility_schedule_file": schedule}
            _write_cycles(folder / profiles, folder / schedule, measured=name != NOT_MEASURED, rng=rng)
        buildings[member] = {"deferrable_appliances": files}
    (folder / "schema.json").write_text(json.dumps({"buildings": buildings}))


def _write_cycles(profiles: Path, schedule: Path, *, measured: bool, rng: np.random.Generator) -> None:
    profiles.parent.mkdir(exist_ok=True)
    loads = [rng.uniform(0.01, 0.5, int(rng.integers(3, 9))) for _ in range(6)]
    pl.DataFrame(
        {
            "profile_id": [f"P{i}" for i in range(6)],
            "program": "measured_candidate_variant" if measured else "somebody_imagined_it",
            "total_energy_kwh": [load.sum() for load in loads],
            "load_profile": [json.dumps(load.tolist()) for load in loads],
        }
    ).write_parquet(profiles)
    days = np.flatnonzero(rng.random(731) < 0.5)  # of 2023 and 2024
    earliest = days * 96 + rng.integers(7 * 4, 16 * 4, days.size)
    pl.DataFrame(
        {
            "profile_id": [f"P{i}" for i in rng.integers(0, 6, days.size)],
            "earliest_start_time_step": earliest,
            "deadline_time_step": earliest + rng.integers(9, 26, days.size),
            "year": [(datetime(2023, 1, 1, tzinfo=UTC) + timedelta(days=day)).year for day in days.tolist()],
        }
    ).write_parquet(schedule)
