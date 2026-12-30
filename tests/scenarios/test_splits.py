"""Who belongs to each split was decided before any training. Here it is worked out again with its rules.

The names in the file are in Spanish because the study that made it computed its fingerprints with them.
"""

import json
from collections.abc import Callable, Iterable
from hashlib import sha256
from itertools import accumulate, combinations, pairwise
from typing import Any

import numpy as np
import polars as pl
import pytest

from energypilot.config import data_folder
from energypilot.scenarios._splits import SEEDS, SPLITS, appliance_members, blocks_2022, car_users, cycles_year, homes_2022

PARTS = ("entrenamiento", "validacion", "prueba")
STUDY = "f15159c91139d15275bddb9abcd1daca0e521874bb6a37ad8684f4f33b8fa8f9"  # SHA-256 of the file that the study left
DAYS_OF_THE_MONTHS = (31, 30, 31, 30, 31, 31, 28, 31, 30, 31, 30, 31)  # from August to July


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def fingerprint(parts: dict[str, Any], **writing: Any) -> str:
    return digest(json.dumps(parts, sort_keys=True, **writing))[:16]


def shared_out(names: Iterable[Any], salt: str, part_of: Callable[[int, int], str]) -> dict[str, list[Any]]:
    """The names in the order of their SHA-256, so that nobody chooses. ``part_of`` says where the i-th of n goes."""
    order = sorted(names, key=lambda name: digest(f"energypilot/v1/{salt}{name}"))
    parts: dict[str, list[Any]] = {}
    for i, name in enumerate(order):
        parts.setdefault(part_of(i, len(order)), []).append(name)
    return {part: sorted(those) for part, those in parts.items()}


def sixty_twenty_twenty(i: int, n: int) -> str:
    return PARTS[0] if i < 0.6 * n else PARTS[1] if i < 0.8 * n else PARTS[2]


def everybody(topic: str) -> list[Any]:
    return [name for part in PARTS for name in SPLITS[topic].get(part, [])]


def test_the_file_is_the_one_that_the_study_left_and_the_appliances() -> None:
    study = {topic: parts for topic, parts in SPLITS.items() if topic != "aparatos_pt_rec_30"}

    assert digest(json.dumps(study, indent=1, sort_keys=True)) == STUDY


def test_the_users_of_the_cars() -> None:
    parts = shared_out(everybody("coches_noruega"), "noruega/", sixty_twenty_twenty)

    assert SPLITS["coches_noruega"] == {"huella": "b4f35b86d3e55048", **parts}
    assert fingerprint(parts) == "b4f35b86d3e55048"
    assert [len(car_users(part)) for part in ("train", "validation", "test")] == [78, 26, 25]


def test_the_members_with_appliances() -> None:
    """The ten members that have some are shared out 6, 2 and 2."""
    parts = shared_out(everybody("aparatos_pt_rec_30"), "appliances/", lambda i, _: PARTS[(i >= 6) + (i >= 8)])

    assert SPLITS["aparatos_pt_rec_30"] == {"huella": fingerprint(parts), **parts}
    numbers = {part: [int(name[-3:]) for name in appliance_members(part)] for part in ("train", "validation", "test")}
    assert numbers == {"train": [6, 9, 12, 14, 18, 21], "validation": [22, 30], "test": [2, 26]}
    assert [cycles_year(part) for part in ("train", "validation", "test")] == [2023, 2023, 2024]


def test_the_flemish_homes() -> None:
    kept = SPLITS["flandes"]
    groups = {
        group: shared_out([*homes["validacion"], *homes["prueba"]], "fluvius/", lambda i, n: PARTS[1] if i < n // 2 else PARTS[2])
        for group, homes in kept.items()
        if group != "huella"
    }

    assert kept == {"huella": "3ab0ab9da1f74d96", **groups}
    assert fingerprint(groups, separators=(",", ":")) == "3ab0ab9da1f74d96"


def test_the_californian_district() -> None:
    """Its groups of homes that behave alike need the data. Here the lists are only compared with their fingerprint."""
    parts = {part: SPLITS["california"][part] for part in PARTS}

    assert fingerprint(parts) == SPLITS["california"]["huella"] == "7ca06d94622d1050"
    assert [len(homes) for homes in parts.values()] == [60, 20, 20]


def test_the_rows_of_every_month() -> None:
    *starts, end = accumulate((24 * days for days in DAYS_OF_THE_MONTHS), initial=1)

    assert blocks_2022("train") == tuple((m, m + 312) for m in starts)
    assert blocks_2022("validation") == tuple((m + 336, m + 480) for m in starts)
    whole_days_left = [min(168, (after - 1 - (m + 504)) // 24 * 24) for m, after in pairwise([*starts, end])]
    assert blocks_2022("test") == tuple((m + 504, m + 504 + rows) for m, rows in zip(starts, whole_days_left, strict=True))
    assert whole_days_left.count(168) == 11
    assert min(whole_days_left) == 144  # February


def test_nobody_is_in_two_splits() -> None:
    for topic in ("viviendas_2022", "coches_noruega", "aparatos_pt_rec_30", "california"):
        names = everybody(topic)
        assert len(set(names)) == len(names), topic


def test_the_broken_homes_are_in_none() -> None:
    homes = {home for part in ("train", "validation", "test") for home in homes_2022(part)}

    assert homes == set(range(1, 18)) - {12, 14, 15}
    assert {home for broken in SPLITS["averiadas_2022"].values() for home in broken} == {12, 14, 15}


def character(home: int, roofs: dict[str, Any]) -> list[float]:
    """Demand of the year, almost the highest one, how much of it comes in the evening and in summer, sun and what it covers."""
    folder = data_folder() / "citylearn-2022"
    x = pl.read_csv(folder / f"Building_{home}.csv", columns=["month", "hour", "non_shiftable_load", "solar_generation"])
    load, sun = x["non_shiftable_load"].to_numpy(), x["solar_generation"].to_numpy() / 1000
    evening, summer = x["hour"].is_between(17, 21).to_numpy(), x["month"].is_between(6, 9).to_numpy()
    roof_kw = roofs[f"Building_{home}"]["pv"]["attributes"]["nominal_power"]
    year = load.sum()
    peak = np.quantile(load, 0.995)
    return [year, peak, load[evening].sum() / year, load[summer].sum() / year, sun.sum(), roof_kw * sun.sum() / year]


@pytest.mark.integration
@pytest.mark.usefixtures("published")
def test_the_homes_are_those_that_leave_three_groups_as_alike_as_possible() -> None:
    """They are few, so somebody looked at them. Of all the ways to part them in 6, 4 and 4, this is the one whose groups
    differ least in the worst of the six numbers of their ``character``.
    """
    roofs = json.loads((data_folder() / "citylearn-2022" / "schema.json").read_text())["buildings"]
    homes = np.array(sorted(everybody("viviendas_2022")))
    numbers = np.array([character(home, roofs) for home in homes.tolist()])
    numbers = (numbers - numbers.mean(0)) / numbers.std(0)

    ways: list[tuple[list[int], ...]] = []
    for six in combinations(range(homes.size), 6):
        first, *rest = (i for i in range(homes.size) if i not in six)
        ways += (([*six], [first, *three], [i for i in rest if i not in three]) for three in combinations(rest, 3))
    groups = [np.array(group) for group in zip(*ways, strict=True)]  # each one, [ways, homes]
    means = [numbers[group].mean(1) for group in groups]
    worst = np.max([abs(one - other).max(1) for one, other in combinations(means, 2)], axis=0)

    chosen = {part: homes[group[worst.argmin()]].tolist() for part, group in zip(PARTS, groups, strict=True)}
    assert chosen == SPLITS["viviendas_2022"]


def test_the_seeds_do_not_overlap() -> None:
    assert (SEEDS["train"], SEEDS["validation"]) == (range(10_000), range(10_000, 20_000))
    assert SEEDS["test"].start == 50_000


@pytest.mark.parametrize("part", ["train", "validation", "test"])
def test_every_part_is_ready_to_be_used(part: Any) -> None:
    assert all(isinstance(home, int) for home in homes_2022(part))
    assert all(isinstance(user, str) for user in car_users(part))
