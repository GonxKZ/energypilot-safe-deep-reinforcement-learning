"""The appliances: how much energy their cycles take, how fast and between which hours, from the files of the source."""

import importlib
import json
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from energypilot.config import data_folder
from energypilot.scenarios._appliances import appliances
from energypilot.scenarios._splits import Part, appliance_members, cycles_year
from energypilot.scenarios._stays import Calendar
from energypilot.sources.base import Download
from tests.scenarios.conftest import Data
from tests.scenarios.invented import NOT_MEASURED

YEAR = Calendar(day_of_year=213, day_of_week=0, first_row=1, rows=8760)
START, QUARTER = datetime(2023, 1, 1, tzinfo=UTC), timedelta(minutes=15)


def step(text: str) -> int:
    """Which quarter of an hour since 2023, in UTC, begins at that time of Lisbon."""
    return (datetime.fromisoformat(text).replace(tzinfo=ZoneInfo("Europe/Lisbon")) - START) // QUARTER


def profile(name: str, *quarters: float, program: str = "measured_candidate_variant") -> dict[str, Any]:
    return {"profile_id": name, "program": program, "total_energy_kwh": sum(quarters), "load_profile": json.dumps(quarters)}


def cycle(name: str, earliest: str, last: str) -> dict[str, Any]:
    """A cycle that may run from one time of Lisbon until the end of the quarter that begins at another."""
    return {
        "profile_id": name,
        "earliest_start_time_step": step(earliest),
        "deadline_time_step": step(last),
        "year": int(earliest[:4]),
    }


CYCLES: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {
    "washer": (
        [profile("short", 0.1, 0.4), profile("long", 0.2, 0.1, 0.3)],
        [
            cycle("long", "2023-08-07T10:00", "2023-08-07T14:45"),  # in summer, Lisbon is one hour ahead of UTC
            cycle("short", "2023-12-04T10:15", "2023-12-04T14:30"),  # and in winter it is not
            cycle("short", "2024-08-05T10:00", "2024-08-05T14:45"),
        ],
    ),
    "imagined": (
        [profile("short", 0.1, program="somebody_imagined_it")],
        [cycle("short", "2023-08-07T10:00", "2023-08-07T14:45")],
    ),
}


@pytest.fixture
def few(monkeypatch: pytest.MonkeyPatch) -> None:
    """A source with two appliances of the same member. Nobody measured one of them."""
    offered = {
        name: {"cycle_profiles_file": f"{name}/profiles", "flexibility_schedule_file": f"{name}/schedule"} for name in CYCLES
    }
    schema = {"buildings": {"Member_001": {"deferrable_appliances": offered}}}

    def read(_: Download, path: str) -> bytes:
        if path == "schema.json":
            return json.dumps(schema).encode()
        name, table = path.split("/")
        file = BytesIO()
        pl.DataFrame(CYCLES[name][table == "schedule"]).write_parquet(file)
        return file.getvalue()

    monkeypatch.setattr(Download, "read", read)


@pytest.mark.usefixtures("few")
def test_a_cycle_may_run_between_two_local_times_as_fast_as_its_highest_quarter() -> None:
    (washer,) = appliances(["Member_001"], 2023, YEAR)

    assert (washer.name, washer.efficiency, washer.least_kw, washer.export_kw) == ("washer", 1.0, 0.0, 0.0)
    assert washer.import_kw == pytest.approx(4 * 0.4)
    assert washer.capacity_kwh == pytest.approx(0.6)
    # The 4th of December comes 119 days after the 7th of August. The windows are 10:00 to 15:00 and 10:15 to 14:45.
    assert washer.first.tolist() == [1 + 10, 1 + 119 * 24 + 11]
    assert washer.rows.tolist() == [5, 3]
    assert washer.arrival_kwh.tolist() == [0.0, 0.0]
    assert washer.target_kwh == pytest.approx([0.6, 0.5])


@pytest.mark.usefixtures("few")
def test_each_year_has_its_cycles() -> None:
    (washer,) = appliances(["Member_001"], 2024, YEAR)

    assert (washer.first.tolist(), washer.rows.tolist()) == ([1 + 10], [5])
    assert washer.capacity_kwh == pytest.approx(0.5)


@pytest.mark.usefixtures("few")
def test_with_four_times_more_energy_it_takes_the_same_time() -> None:
    (usual,), (bigger,) = appliances(["Member_001"], 2023, YEAR), appliances(["Member_001"], 2023, YEAR, scale=4.0)

    assert bigger.target_kwh == pytest.approx(4 * usual.target_kwh)
    assert (bigger.capacity_kwh, bigger.import_kw) == pytest.approx((4 * usual.capacity_kwh, 4 * usual.import_kw))
    assert (bigger.first.tolist(), bigger.rows.tolist()) == (usual.first.tolist(), usual.rows.tolist())


def worked_out_apart(name: str, files: dict[str, str], year: int) -> list[tuple[int, int, float]]:
    """First row, rows and energy of every cycle, one after another and with the dates of Python."""
    folder = data_folder() / "pt-rec-30"
    energy = {
        one["profile_id"]: one["total_energy_kwh"]
        for one in _rows(folder / files["cycle_profiles_file"])
        if one["program"] == "measured_candidate_variant"
    }
    start = datetime.fromisoformat(f"{year}-08-01")
    while start.weekday() != 0:
        start += timedelta(days=1)
    cycles = [
        one for one in _rows(folder / files["flexibility_schedule_file"]) if one["year"] == year and one["profile_id"] in energy
    ]
    last_cycle = max(local_time(one["earliest_start_time_step"]) for one in cycles).date()
    whole: list[tuple[int, int, float]] = []
    for one in cycles:
        begins, ends = local_time(one["earliest_start_time_step"]), local_time(one["deadline_time_step"] + 1)
        later = timedelta(weeks=52) if begins < start else timedelta()
        if begins < start and (begins + later).date() <= last_cycle:
            continue
        first, last = -((start - begins - later) // timedelta(hours=1)), (ends + later - start) // timedelta(hours=1)
        if begins + later < start + timedelta(weeks=52) and first < last < 8760:
            whole.append((1 + first, last - first, energy[one["profile_id"]]))
    kept: list[tuple[int, int, float]] = []
    for first, rows, needs in sorted(whole):
        if not kept or first > kept[-1][0] + kept[-1][1]:
            kept.append((first, rows, needs))
    return kept


def local_time(quarters: int) -> datetime:
    return (START + quarters * QUARTER).astimezone(ZoneInfo("Europe/Lisbon")).replace(tzinfo=None)


def _rows(path: Path) -> list[dict[str, Any]]:
    """Not with Polars, which is what the program uses."""
    parquet: Any = importlib.import_module("pyarrow.parquet")
    return parquet.read_table(path).to_pylist()


@pytest.mark.parametrize(("part", "measured"), [("train", 12), ("validation", 3), ("test", 3)])
def test_every_cycle_is_the_one_worked_out_apart(data: Data, part: Part, measured: int) -> None:
    members, year = appliance_members(part), cycles_year(part)
    homes = json.loads((data_folder() / "pt-rec-30" / "schema.json").read_text())["buildings"]
    files = {name: paths for member in members for name, paths in homes[member]["deferrable_appliances"].items()}

    found = {one.name: one for one in appliances(members, year, YEAR)}

    assert set(found) == set(files) - {NOT_MEASURED}
    assert len(found) == measured
    for name, one in found.items():
        apart = worked_out_apart(name, files[name], year)
        assert list(zip(one.first.tolist(), one.rows.tolist(), strict=True)) == [(first, rows) for first, rows, _ in apart], name
        assert one.target_kwh == pytest.approx([needs for *_, needs in apart])
        assert (one.target_kwh <= one.capacity_kwh).all()
        assert one.first.size > 20, "an appliance that hardly runs says nothing"
    if data.real:
        assert min(one.target_kwh.min() for one in found.values()) > 0.01
        assert max(one.capacity_kwh for one in found.values()) < 5.0
