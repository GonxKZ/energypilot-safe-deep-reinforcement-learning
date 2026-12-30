"""Nothing that a control will be tested with has helped to make it. This goes over every bank of ``configs/scenarios``.

What a bank took from its sources is read from its numbers, because its labels could lie. A new file there is covered at once.
If its homes have other names, ``YEARS`` has to say how to read what they used during a whole year.
"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from io import BytesIO
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from energypilot.config import load_choice
from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank, Split
from energypilot.scenarios._gate import ClosedSplit
from energypilot.scenarios._gate import test_split_open as split_open  # with its own name, pytest would run it as a test
from energypilot.scenarios._splits import SEEDS
from energypilot.sources import citylearn_2022
from energypilot.sources.base import Download
from tests.contracts.banks import still_bank
from tests.contracts.check_banks import check_bank
from tests.scenarios.conftest import Data
from tests.scenarios.invented import BROKEN_HOMES

SCENARIOS = "energypilot.scenarios"
FILES = {file.stem: file for file in sorted((Path(__file__).parents[2] / "configs" / "scenarios").glob("*.yaml"))}
# On purpose, these two have homes, cars and appliances that a policy has seen: only the weeks are new.
KNOWN_PEOPLE = {"e0", "e1"}
PEOPLE = ("homes", "cars", "appliances")


def _year_of_2022(number: str) -> Floats:
    table = pl.read_csv(citylearn_2022.SOURCE.read(f"Building_{number}.csv"), columns=["non_shiftable_load"])
    return table.to_series().to_numpy()


YEARS: dict[str, Callable[[str], Floats]] = {"building": _year_of_2022}  # by what comes before the last - of the name of a home


@dataclass(frozen=True, kw_only=True)
class Taken:
    """What a bank took from its sources."""

    split: Split
    fingerprint: str
    homes: frozenset[Any]
    cars: frozenset[Any]  # by their capacity, because no two users have the same
    appliances: frozenset[Any]  # by their energy for each kW, which does not change if both are multiplied
    decided: frozenset[Any]  # days, by their weather and their CO2
    free: frozenset[Any]  # the days before the first decision and after the last one
    seeds: frozenset[Any]
    tariffs: frozenset[Any]  # by their two extremes


def taken(bank: ScenarioBank) -> Taken:
    x, v, day = bank.series, bank.devices, round(24 / bank.step_hours)
    seeds = [re.search(r"-(\d{5})(-stage-\d)?$", name) for name in bank.ids]
    assert (x.hour_of_day[:, 0] == 0).all(), f"{bank.name} does not begin at midnight"

    def sizes(kind: str) -> Any:
        chosen = [d for d, name in enumerate(v.kind) if name == kind]
        return v.capacity_kwh[..., chosen].ravel(), v.import_kw[..., chosen].ravel()

    def some(values: Iterable[float]) -> frozenset[Any]:
        return frozenset(round(value, 6) for value in values if value > 0)

    sky = np.stack([np.nan_to_num(x.outdoor_c), x.co2_kg], -1).round(6)
    days = sky.reshape(len(bank.ids), -1, 2 * day)
    begins = np.arange(days.shape[1]) * day
    decides = (begins + day > bank.first_row[:, None]) & (begins < bank.last_row[:, None])
    energy, power = sizes("appliance")
    return Taken(
        split=bank.split,
        fingerprint=bank.fingerprint,
        homes=frozenset(home for homes in bank.homes for home in homes),
        cars=some(sizes("car")[0].tolist()),
        appliances=some((energy / np.maximum(power, 1e-9)).tolist()),
        decided=frozenset(one.tobytes() for one in days[decides]),
        free=frozenset(one.tobytes() for one in days[~decides]),
        seeds=frozenset(int(seed[1]) if seed else bank.ids[g] for g, seed in enumerate(seeds)),
        tariffs=frozenset(zip(x.buy.min(1).round(9).tolist(), x.buy.max(1).round(9).tolist(), strict=True)),
    )


def leaks(banks: dict[str, Taken]) -> list[str]:
    """What should be in one split and is in two."""
    found: list[str] = []
    for one, other in combinations(banks, 2):
        a, b = banks[one], banks[other]
        if a.split == b.split:
            continue
        shared = {name: getattr(a, name) & getattr(b, name) for name in (*PEOPLE, "decided", "seeds", "tariffs")}
        if {one, other} & KNOWN_PEOPLE:
            shared |= dict.fromkeys(PEOPLE, frozenset[Any]())
        shared["free days, decided in the other"] = a.free & b.decided | a.decided & b.free
        found += [f"{one} and {other} share {len(things)} {name}" for name, things in shared.items() if things]
    return found


@pytest.fixture(scope="module")
def looked_at() -> dict[tuple[bool, str], Taken]:
    """What the banks took, without the banks: all of them at once would need a gigabyte."""
    return {}


type Look = Callable[[str], Taken]


@pytest.fixture
def look(data: Data, looked_at: dict[tuple[bool, str], Taken]) -> Look:
    def at(name: str) -> Taken:
        if (data.real, name) not in looked_at:
            with split_open("check"):
                looked_at[data.real, name] = taken(load_choice(FILES[name], SCENARIOS).make(SCENARIOS))
        return looked_at[data.real, name]

    return at


@pytest.mark.parametrize("name", FILES)
def test_a_bank_is_valid_and_that_of_a_test_is_only_seen_without_its_prices(
    data: Data, looked_at: dict[tuple[bool, str], Taken], name: str
) -> None:
    choice = load_choice(FILES[name], SCENARIOS)
    refused = ""
    try:
        bank = choice.make(SCENARIOS)
    except ClosedSplit as closed:
        refused = str(closed)
        with split_open("check"):
            bank = choice.make(SCENARIOS)

    looked_at[data.real, name] = taken(bank)  # the next tests will need it, and to build it again takes a while
    check_bank(bank)
    assert (bank.split == "test") == bool(refused)
    if refused:
        assert "`energypilot study final` opens it" in refused
        for price in (bank.series.buy, bank.series.sell, bank.peak_price, bank.batteries.wear_price):
            assert np.isnan(price).all()


def test_nothing_is_in_two_splits(look: Look) -> None:
    """Neither a home, a user, an appliance, a row, a seed nor a tariff. And no free day of a split is decided in another."""
    assert leaks({name: look(name) for name in FILES}) == []


@pytest.mark.parametrize(
    ("shared", "told"),
    [
        *((name, f"share 1 {name}") for name in (*PEOPLE, "decided", "seeds", "tariffs")),
        ("free", "share 1 free days, decided in the other"),
    ],
)
def test_a_leak_would_be_found(shared: str, told: str) -> None:
    train, test = (taken(replace(still_bank(), split=split)) for split in ("train", "test"))
    own = {name: frozenset({name}) for name in (*PEOPLE, "decided", "free", "seeds", "tariffs")}
    clean = replace(train, **own), replace(test, **{name: frozenset({f"another of {name}"}) for name in own})
    assert leaks({"train": clean[0], "e2": clean[1]}) == []

    leaked = replace(clean[1], **{shared: own["decided" if shared == "free" else shared]})

    assert leaks({"train": clean[0], "e2": leaked}) == [f"train and e2 {told}"]


def test_every_seed_is_one_of_those_of_its_split(look: Look) -> None:
    for name in FILES:
        found = look(name)
        assert found.split != "synthetic"
        assert found.seeds <= set(SEEDS[found.split]), name


def test_no_home_behaves_like_one_of_another_split(look: Look) -> None:
    """Two homes with the same meter, or a copy of one with some noise, would go together hour by hour."""
    split_of: dict[str, set[Split]] = {}
    for name in FILES.keys() - KNOWN_PEOPLE:
        for home in look(name).homes:
            split_of.setdefault(home, set()).add(look(name).split)
    by_place: dict[str, list[str]] = {}
    for home in sorted(split_of):
        by_place.setdefault(home.rpartition("-")[0], []).append(home)

    assert by_place.keys() <= YEARS.keys(), "say in YEARS how to read what those homes used during a year"
    for place, homes in by_place.items():
        years = np.stack([YEARS[place](home.rpartition("-")[2]) for home in homes])
        together: Any = np.corrcoef(years)
        for (i, one), (j, other) in combinations(enumerate(homes), 2):
            assert split_of[one] == split_of[other] or together[i, j] <= 0.9, f"{one} and {other}: {together[i, j]:.3f}"


@pytest.mark.parametrize("name", FILES)
def test_a_bank_does_not_need_what_nobody_may_read(look: Look, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """The columns ``*_predicted_*``, which hold the exact future, and the homes with a broken meter are not there any more."""
    before, whole = look(name).fingerprint, Download.read
    files_of_broken = {f"Building_{number}.csv" for number in BROKEN_HOMES}

    def read(source: Download, path: str) -> bytes:
        assert path not in files_of_broken, f"{path} is broken"
        content = whole(source, path)
        return (
            without_predictions(content) if path.endswith(".csv") and b"_predicted_" in content.partition(b"\n")[0] else content
        )

    monkeypatch.setattr(Download, "read", read)
    with split_open("check"):
        bank = load_choice(FILES[name], SCENARIOS).make(SCENARIOS)

    assert bank.fingerprint == before


def without_predictions(content: bytes) -> bytes:
    file = BytesIO()
    table = pl.read_csv(content, infer_schema=False)  # as texts, so that every number stays as it was
    table.select(name for name in table.columns if "_predicted_" not in name).write_csv(file)
    return file.getvalue()
