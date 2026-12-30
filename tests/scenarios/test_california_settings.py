"""Everything that a study sweeps is a setting of the bank, and it changes that and nothing else."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from energypilot.config import ConfigError, load_choice
from energypilot.contracts.arrays import Floats
from tests.contracts.compare import arrays_of
from tests.scenarios.conftest import Data

CAR, APPLIANCE = 0, 1
OF_A_CYCLE = {"devices.capacity_kwh", "devices.import_kw", "devices.target_kwh", "devices.reachable_kwh"}


def changes(data: Data, bank: str, **settings: Any) -> dict[str, tuple[Floats, Floats]]:
    """The arrays that a setting changes: how they are without it and with it."""
    usual, other = data.bank(bank=bank), data.bank(bank=bank, **settings)
    assert (usual.ids, usual.groups, usual.homes, usual.blocks) == (other.ids, other.groups, other.homes, other.blocks)
    assert usual.fingerprint != other.fingerprint
    before, after = arrays_of(usual), arrays_of(other)
    return {path: (before[path], after[path]) for path in before if not np.array_equal(before[path], after[path], equal_nan=True)}


@pytest.mark.parametrize(
    ("bank", "setting", "value", "path", "given"),
    [
        ("validation", "wear_price", 0.1, "batteries.wear_price", 0.1),
        ("validation", "wear_price", 0.0, "batteries.wear_price", 0.0),
        ("validation", "peak_price", 9.0, "peak_price", 9.0),
        ("validation", "peak_floor_kw", 1.0, "peak_floor_kw", 1.0),
        ("validation", "home_import_kw", 4.6, "series.home_import_kw", 4.6),
        ("validation", "home_import_kw", None, "series.home_import_kw", np.inf),
        ("validation", "community_import_kw", 10.0, "series.community_import_kw", 10.0),
        ("validation", "community_import_kw", None, "series.community_import_kw", np.inf),
        ("train", "home_import_kw", 4.6, "series.home_import_kw", 4.6),  # here the usual limits are drawn
        ("train", "community_import_kw", None, "series.community_import_kw", np.inf),
    ],
)
def test_a_number_goes_to_its_place_and_nothing_else_moves(
    data: Data, bank: str, setting: str, value: float | None, path: str, given: float
) -> None:
    changed = changes(data, bank, **{setting: value})

    assert set(changed) == {path}
    assert (changed[path][1] == given).all()


def test_limits_may_be_drawn_in_any_bank(data: Data) -> None:
    of_homes = changes(data, "validation", home_import_kw=[3.0, 9.0])
    of_all = changes(data, "validation", community_import_kw=[8.0, 9.0])

    assert set(of_homes) == {"series.home_import_kw"}
    assert set(of_homes["series.home_import_kw"][1].ravel().tolist()) == {3.0, 9.0}
    assert set(of_all) == {"series.community_import_kw"}
    drawn = of_all["series.community_import_kw"][1][:, 0]
    assert ((drawn >= 8) & (drawn <= 9)).all()
    assert len(set(drawn.tolist())) == 48


def test_appliances_with_more_energy_take_the_same_time(data: Data) -> None:
    changed = changes(data, "validation", appliance_scale=4.0)

    assert set(changed) == OF_A_CYCLE
    for before, after in changed.values():
        assert (after[..., CAR] == before[..., CAR]).all()
        assert after[..., APPLIANCE] == pytest.approx(4 * before[..., APPLIANCE])


def test_a_car_may_give_energy_back(data: Data) -> None:
    changed = changes(data, "validation", car_export_kw=5.0)

    assert set(changed) == {"devices.export_kw"}
    before, after = changed["devices.export_kw"]
    chargers = data.bank(bank="validation").devices.import_kw[..., CAR]
    assert (before == 0).all()
    assert (after[..., CAR] == np.minimum(chargers, 5.0)).all()
    assert (after[..., APPLIANCE] == 0).all()


def read(folder: Path, settings: str) -> dict[str, Any]:
    file = folder / "bank.yaml"
    file.write_text(f"name: california-2022\nsettings: {{ {settings} }}\n")
    return load_choice(file, "energypilot.scenarios").settings


def test_the_file_of_a_run_says_every_setting_also_the_limits_that_depend_on_the_bank(tmp_path: Path) -> None:
    usual = {
        "wear_price": 0.06,
        "peak_price": 4.81,
        "peak_floor_kw": 2.5,
        "appliance_scale": 1.0,
        "car_export_kw": 0.0,
    }

    assert read(tmp_path, "bank: e2") == {"bank": "e2", "home_import_kw": 5.75, "community_import_kw": 14.0, **usual}
    drawn = {"home_import_kw": [4.6, 5.75, 6.9], "community_import_kw": [12.0, 18.0]}
    assert read(tmp_path, "bank: train-varied") == {"bank": "train-varied", **drawn, **usual}


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        ("bank: e7", r"settings: there is no bank called 'e7'; there are train, "),
        ("wear_price: -0.1", r"settings\.wear_price: Input should be greater than or equal to 0"),
        ("home_import_kw: 0", r"settings\.home_import_kw\S*: Input should be greater than 0"),
        ("home_import_kw: []", r"settings: home_import_kw has no limit from which to draw; write null for none"),
        ("community_import_kw: [18, 12]", r"settings: the first end of the interval of community_import_kw is above the second"),
        ("community_import_kw: [12, 15, 18]", r"settings\.community_import_kw.*: Tuple should have at most 2 items"),
        ("appliance_scale: 0", r"settings\.appliance_scale: Input should be greater than 0"),
        ("car_export_kw: -1", r"settings\.car_export_kw: Input should be greater than or equal to 0"),
    ],
)
def test_a_setting_that_makes_no_sense_is_refused_by_its_name(tmp_path: Path, settings: str, reason: str) -> None:
    with pytest.raises(ConfigError, match=reason):
        read(tmp_path, settings)


@pytest.mark.parametrize("settings", ["bank: e7", "wear_price: -0.1"])
def test_one_mistake_is_told_once(tmp_path: Path, settings: str) -> None:
    """The limits that nobody wrote depend on the bank, and that is no reason to complain about them."""
    with pytest.raises(ConfigError) as refused:
        read(tmp_path, settings)

    assert len(str(refused.value).splitlines()) == 1
