"""The banks of the Californian homes: how many scenarios they have, where every number comes from and how they are named."""

import csv
import json
from collections import Counter
from collections.abc import Sequence
from itertools import product
from typing import Any

import numpy as np
import polars as pl
import pytest

from energypilot.config import data_folder
from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.scenario import ScenarioBank
from energypilot.registry import Choice
from energypilot.scenarios._splits import blocks_2022
from energypilot.simulation.episode import run_episodes
from energypilot.sources.base import Download
from tests.contracts.compare import arrays_of, assert_same
from tests.contracts.pieces import boxes, rule, simulate
from tests.scenarios.by_hand import read_users, stays
from tests.scenarios.conftest import Data
from tests.scenarios.invented import PARTS, WRONG

CAR, APPLIANCE, DAY = 0, 1, 24
DAYS_OF_EACH_MONTH = {"train": 13, "validation": 6, "test": 7}
STAGES = ("stage-1", "stage-2", "stage-3")
EVERY = ("train", "train-varied", "train-stages", "validation", "validation-varied", "e0", "e1", "e2")


def rows_in(bank: ScenarioBank) -> int:
    return bank.series.buy.shape[1]


def of_group(bank: ScenarioBank, group: str) -> list[int]:
    return [g for g, name in enumerate(bank.groups) if name == group]


@pytest.mark.parametrize(
    ("name", "split", "groups", "communities", "draws"),
    [
        ("train", "train", ("nominal",), 15, 4),
        ("train-varied", "train", ("randomized",), 15, 4),
        ("train-stages", "train", STAGES, 15, 4),
        ("validation", "validation", ("nominal",), 1, 4),
        ("validation-varied", "validation", ("randomized",), 1, 4),
        ("e0", "validation", ("nominal",), 4, 1),
        ("e1", "test", ("nominal",), 4, 1),
        ("e2", "test", ("nominal",), 1, 4),
    ],
)
def test_the_size_of_every_bank(data: Data, name: str, split: str, groups: Sequence[str], communities: int, draws: int) -> None:
    bank = data.bank(bank=name)

    scenarios = communities * 12 * draws
    assert (bank.name, bank.split, bank.step_hours) == (f"california-2022-{name}", split, 1.0)
    assert Counter(bank.groups) == dict.fromkeys(groups, scenarios)
    assert scenarios == (720 if split == "train" else 48)
    for group in groups:
        those = of_group(bank, group)
        assert Counter((bank.homes[g], bank.blocks[g]) for g in those) == dict.fromkeys(
            product({bank.homes[g] for g in those}, {bank.blocks[g] for g in those}), draws
        )
        assert len({bank.homes[g] for g in those}) == communities
        assert len({bank.blocks[g] for g in those}) == 12
    days: Counter[float] = Counter(((bank.last_row - bank.first_row) / DAY).tolist())
    february = {6.0: scenarios // 12} if split == "test" else {}
    assert days == {DAYS_OF_EACH_MONTH[split]: scenarios * len(groups) - sum(february.values()), **february}
    assert bank.devices.kind == ("car", "appliance")


@pytest.mark.parametrize("name", EVERY)
def test_there_is_a_free_day_before_and_another_after(data: Data, name: str) -> None:
    bank = data.bank(bank=name)

    rows = rows_in(bank)
    assert (bank.first_row == DAY).all()
    assert (rows - bank.last_row >= DAY).all()
    assert rows - bank.last_row.max() == DAY
    assert (bank.series.hour_of_day[:, 0] == 0).all()
    everyone = np.arange(len(bank.ids))
    assert (bank.series.period_rows_left[everyone, bank.first_row] == bank.last_row - bank.first_row).all()
    assert (bank.series.period_rows_left[everyone, bank.last_row] == rows - bank.last_row).all()


PRINTS: dict[bool, dict[str, str]] = {  # with the published files or, if not, with the invented ones
    False: {
        "train": "ae74d77c724f490e",
        "train-varied": "0c4e072871902681",
        "train-stages": "51a4015616fc27a4",
        "validation": "d7feb21bfff8afd6",
        "validation-varied": "4411fe7b632fb8cf",
        "e0": "0f424378fcb9f1d4",
        "e1": "d1a56009f0a695b5",
        "e2": "7692d9fc1fc4f285",
    },
    True: {},
}


@pytest.mark.parametrize("name", EVERY)
def test_a_bank_is_the_same_wherever_it_is_built(data: Data, name: str) -> None:
    """These fingerprints were written down on another machine, or at least in another run."""
    assert data.bank(bank=name).fingerprint[:16] == PRINTS[data.real].get(name)


def column(path: str, name: str) -> Floats:
    """A column of a file of the homes, read by hand."""
    with (data_folder() / "citylearn-2022" / path).open(encoding="utf-8") as file:
        return np.array([float(row[name]) for row in csv.DictReader(file)])


def year_of(home: str) -> tuple[Floats, Floats]:
    """Demand and sun of a home during the whole year, in kW."""
    name = f"Building_{home.removeprefix('building-')}"
    schema = json.loads((data_folder() / "citylearn-2022" / "schema.json").read_text())
    roof_kw = schema["buildings"][name]["pv"]["attributes"]["nominal_power"]
    return column(f"{name}.csv", "non_shiftable_load"), column(f"{name}.csv", "solar_generation") * roof_kw / 1000


def rows_of_the_year(bank: ScenarioBank) -> Ints:
    """Where each row of a bank comes from, [G, T], by the names of its blocks. The free days are the ones around."""
    first = np.array([int(block.split("-")[1]) for block in bank.blocks])
    gone = np.arange(rows_in(bank))
    too_far = gone >= (bank.last_row + DAY)[:, None]  # a block that is shorter than the rest repeats its last free day
    return (first[:, None] - DAY + gone - DAY * too_far) % 8760


@pytest.mark.parametrize("name", ["train", "validation", "e0", "e1", "e2"])
def test_every_number_is_the_one_of_its_home_and_of_its_hour(data: Data, name: str) -> None:
    bank, x = data.bank(bank=name), data.bank(bank=name).series
    rows = rows_of_the_year(bank)

    assert (x.outdoor_c == column("weather.csv", "outdoor_dry_bulb_temperature")[rows]).all()
    assert (x.co2_kg == column("carbon_intensity.csv", "carbon_intensity")[rows]).all()
    assert (x.hour_of_day == column("Building_1.csv", "hour")[rows] - 1).all()
    gone = np.arange(rows_in(bank))
    decided = (gone >= DAY) & (gone < bank.last_row[:, None])
    assert (x.day_of_week == column("Building_1.csv", "day_type")[rows] - 1)[decided].all()  # there, Monday is 1
    for home in {home for homes in bank.homes for home in homes}:
        load, sun = year_of(home)
        for g, b in ((g, homes.index(home)) for g, homes in enumerate(bank.homes) if home in homes):
            assert (x.load_kw[g, :, b] == load[rows[g]]).all()
            assert x.pv_kw[g, :, b] == pytest.approx(sun[rows[g]])


def test_the_season_is_that_of_the_data(data: Data) -> None:
    """The first block begins the 1st of August, and the last one, the 1st of July."""
    x = data.bank(bank="train").series

    assert sorted({int(day) for day in x.day_of_year[:, DAY]}) == [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]


def test_nothing_is_sold_and_the_prices_are_in_a_contract(data: Data) -> None:
    bank = data.bank(bank="train")

    left = rows_in(bank) - np.arange(rows_in(bank))
    assert (bank.series.sell == 0).all()
    assert (bank.series.announced_rows == left).all()
    assert (bank.peak_price == 4.81).all()
    assert (bank.peak_floor_kw == 2.5).all()
    assert (bank.batteries.wear_price == 0.06).all()


def test_learning_pays_any_part_of_the_month_and_the_rest_the_days_that_they_last(data: Data) -> None:
    learnt = data.bank(bank="train").peak_share

    assert 0.15 < learnt.min() < 0.17
    assert 0.98 < learnt.max() < 1
    assert learnt.mean() == pytest.approx((0.15 + 1) / 2, abs=0.03)
    assert data.bank(bank="validation").peak_share == pytest.approx([6 / 30.4] * 48)
    e2 = data.bank(bank="e2")
    assert e2.peak_share == pytest.approx((e2.last_row - e2.first_row) / DAY / 30.4)
    assert Counter(e2.peak_share.round(3).tolist()) == {0.230: 44, 0.197: 4}


def test_learning_meets_several_limits_and_the_rest_only_one(data: Data) -> None:
    train, e2 = data.bank(bank="train").series, data.bank(bank="e2").series

    assert Counter(train.home_import_kw[:, 0].ravel().round(2).tolist()).keys() == {4.6, 5.75, 6.9}
    assert 12 <= train.community_import_kw.min() < 12.1
    assert 17.9 < train.community_import_kw.max() < 18
    assert len(set(train.community_import_kw[:, 0].tolist())) == 720
    for x in (train, e2):
        assert (x.home_import_kw == x.home_import_kw[:, :1]).all()
        assert (x.community_import_kw == x.community_import_kw[:, :1]).all()
        assert np.isinf(x.home_export_kw).all()
        assert np.isinf(x.community_export_kw).all()
    assert (e2.home_import_kw == 5.75).all()
    assert (e2.community_import_kw == 14).all()


def test_the_names_say_which_draw_each_one_is(data: Data) -> None:
    assert data.bank(bank="train").ids[::719] == ("train-00000", "train-00719")
    assert data.bank(bank="train-varied").ids[0] == "train-varied-01000"
    assert data.bank(bank="train-stages").ids[::720] == tuple(f"train-stages-02000-{stage}" for stage in STAGES)
    assert data.bank(bank="validation").ids[-1] == "validation-10047"
    assert data.bank(bank="validation-varied").ids[0] == "validation-varied-11000"
    assert (data.bank(bank="e0").ids[0], data.bank(bank="e1").ids[0]) == ("e0-12000", "e1-50000")
    assert data.bank(bank="e2").ids[0] == "e2-51000"


def part(bank: ScenarioBank, group: str) -> dict[str, Any]:
    """The arrays of the scenarios of a group."""
    those = of_group(bank, group)
    return {path: array[those] for path, array in arrays_of(bank).items() if array.shape[0] == len(bank.ids)}


def test_the_stages_go_from_easy_to_hard_with_the_same_draws(data: Data) -> None:
    bank = data.bank(bank="train-stages")
    first, second, third = (part(bank, stage) for stage in STAGES)

    for easy in (first, second):
        assert np.isinf(easy["series.home_import_kw"]).all()
        assert np.isinf(easy["series.community_import_kw"]).all()
        assert (easy["peak_price"] == 0).all()
    assert np.isfinite(third["series.home_import_kw"]).all()
    assert np.isfinite(third["series.community_import_kw"]).all()
    assert (third["peak_price"] == 4.81).all()
    assert not first["devices.plugged"].any()
    assert not second["devices.plugged"][..., APPLIANCE].any()
    assert (second["devices.plugged"][..., CAR] == third["devices.plugged"][..., CAR]).all()
    assert third["devices.plugged"].any((0, 1, 2)).all()
    changing = {"peak_price", "series.home_import_kw", "series.community_import_kw"}
    for path in third.keys() - changing - {path for path in third if path.startswith("devices.")}:
        assert np.array_equal(first[path], third[path], equal_nan=True), path
        assert np.array_equal(second[path], third[path], equal_nan=True), path


@pytest.mark.parametrize("name", ["train-varied", "validation-varied"])
def test_conditions_vary_for_each_home(data: Data, name: str) -> None:
    bank = data.bank(bank=name)
    rows, shape = rows_of_the_year(bank), bank.batteries.capacity_kwh.shape
    demand, sun = np.empty(shape), np.empty(shape)
    years = {home: year_of(home) for home in {home for homes in bank.homes for home in homes}}
    for g, b in np.ndindex(shape):
        load_kw, sun_kw = (year[rows[g]] for year in years[bank.homes[g][b]])
        demand[g, b], sun[g, b] = (
            bank.series.load_kw[g, :, b].sum() / load_kw.sum(),
            bank.series.pv_kw[g, :, b].sum() / sun_kw.sum(),
        )
        assert bank.series.load_kw[g, :, b] == pytest.approx(demand[g, b] * load_kw)  # the same number at every hour
        assert bank.series.pv_kw[g, :, b] == pytest.approx(sun[g, b] * sun_kw)

    for values, low, high in (
        (bank.batteries.capacity_kwh / 6.4, 0.5, 2.0),
        (bank.batteries.efficiency_scale, 0.9, 1.05),
        (demand, 0.7, 1.3),
        (sun, 0.5, 1.5),
    ):
        assert low <= values.min() < low + 0.05 * (high - low)
        assert high - 0.05 * (high - low) < values.max() <= high
        assert len(set(values.ravel().tolist())) == values.size
    assert bank.batteries.start_kwh == pytest.approx(0.1 * bank.batteries.capacity_kwh)


def test_the_usual_conditions_do_not_vary(data: Data) -> None:
    for name in ("train", "validation", "e2"):
        batteries = data.bank(bank=name).batteries
        assert (batteries.capacity_kwh == 6.4).all()
        assert (batteries.efficiency_scale == 1).all()


def test_e0_and_e1_are_the_same_four_communities_that_a_policy_has_seen(data: Data) -> None:
    e0, e1, train = (data.bank(bank=name) for name in ("e0", "e1", "train"))

    assert e0.homes == e1.homes
    assert set(e0.homes) < set(train.homes)
    seen = {home for homes in e0.homes for home in homes}
    assert len(seen) >= 5  # of the six that there are


def test_the_energy_of_every_car_is_the_one_worked_out_apart(data: Data) -> None:
    """Row by row, charging flat out. What cannot be reached is told as impossible, and never as missing."""
    bank = data.bank(bank="validation")
    users = {user.capacity_kwh: user for user in read_users().values()}  # no two of them have the same

    told = run_episodes(simulate(bank), rule("idle"), boxes()).flows

    departures = 0
    for g, b in product(range(len(bank.ids)), range(4)):
        user, begins = users[bank.devices.capacity_kwh[g, b, CAR]], int(bank.blocks[g].split("-")[1])
        power_kw = min(user.power_kw or 0.0, 7.4)
        held, impossible = np.zeros(6 * DAY), np.zeros(6 * DAY)
        for stay in stays(user):
            first = stay.first - begins
            if first < 0 or first + stay.rows > 6 * DAY:
                continue
            stored = stay.arrival_kwh
            for row in range(first, first + stay.rows):
                lacks = (stay.target_kwh - stored) / 0.95
                stored += 0.95 * min(max(lacks, 1.4), power_kw) if lacks > 1e-6 else 0.0
                held[row] = stored
            impossible[first + stay.rows - 1] = max(stay.target_kwh - stay.arrival_kwh - 0.95 * power_kw * stay.rows, 0.0)
            departures += 1
        assert told.device_kwh[:, g, b, CAR] == pytest.approx(held, abs=1e-6)
        assert told.impossible_kwh[:, g, b, CAR] == pytest.approx(impossible, abs=1e-6)
    assert told.departed[..., CAR].sum() == departures > 300
    assert (told.impossible_kwh[..., CAR] > 0.01).sum() > 10
    assert told.missing_kwh == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("name", ["train", "validation", "e2"])
def test_a_forecast_never_sees_the_days_of_another_split(data: Data, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """In all of those days the homes used a thousand megawatts. When a block begins, ``history`` only has the free day before."""
    split = data.bank(bank=name).split
    forbidden = [row for part in PARTS if part != split for first, last in blocks_2022(part) for row in range(first, last)]
    whole = Download.read

    def read(source: Download, path: str) -> bytes:
        content = whole(source, path)
        if not path.startswith("Building_"):
            return content
        there = pl.int_range(pl.len()).is_in(forbidden)
        measured = (
            pl.when(there).then(WRONG).otherwise(pl.col(one)).alias(one) for one in ("non_shiftable_load", "solar_generation")
        )
        return pl.read_csv(content).with_columns(measured).write_csv().encode()

    monkeypatch.setattr(Download, "read", read)
    bank = Data(real=data.real, built={}).bank(bank=name)
    history = Choice(name="history").make("energypilot.forecasting")(bank)
    everyone, x = np.arange(len(bank.ids)), bank.series

    told = history.outlook(everyone, bank.first_row, 2 * DAY)
    for forecast, measured in ((told.load_kw, x.load_kw), (told.pv_kw, x.pv_kw)):
        free_day = np.swapaxes(measured[:, :DAY], 1, 2)
        assert forecast == pytest.approx(np.concatenate([free_day, free_day], axis=-1))
    for row in range(DAY, int(bank.last_row.max()), 9):
        told = history.outlook(everyone, np.full(everyone.shape, row), DAY)
        assert max(told.load_kw.max(), told.pv_kw.max()) < 100


def test_two_builds_are_the_same(data: Data) -> None:
    fresh = Data(real=data.real, built={})

    assert_same(fresh.bank(bank="validation"), data.bank(bank="validation"), "the second bank is another one", atol=0)
    assert fresh.bank(bank="validation").fingerprint == data.bank(bank="validation").fingerprint
