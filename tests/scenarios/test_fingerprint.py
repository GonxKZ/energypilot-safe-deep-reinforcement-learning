"""Two banks have the same fingerprint if, and only if, they are the same."""

import re
from dataclasses import fields, is_dataclass, replace
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from energypilot.contracts.scenario import ScenarioBank
from energypilot.scenarios._fingerprint import fingerprinted
from tests.contracts.banks import still_bank

BANK = still_bank(scenarios=2, homes=2)


def paths(record: Any, before: str = "") -> list[str]:
    """Every field of a record, and those of the records inside it: ``series.buy``."""
    found: list[str] = []
    for field in fields(record):
        value = getattr(record, field.name)
        found += paths(value, f"{before}{field.name}.") if is_dataclass(value) else [before + field.name]
    return found


def another(value: Any) -> Any:
    """The same thing with a change in the last of its numbers, or of its names."""
    if isinstance(value, np.ndarray):
        array = cast("NDArray[Any]", value).copy()
        array.flat[-1] = ~array.flat[-1] if array.dtype == np.bool_ else np.nan_to_num(array.flat[-1], posinf=9.0) + 1
        return array
    if isinstance(value, tuple):
        return (*value[:-1], another(value[-1]))
    return value + 1 if isinstance(value, float) else f"{value}+"


def with_change(record: Any, path: str) -> Any:
    name, _, inside = path.partition(".")
    old = getattr(record, name)
    return replace(record, **{name: with_change(old, inside) if inside else another(old)})


@pytest.mark.parametrize("path", [path for path in paths(BANK) if path != "fingerprint"])
def test_any_change_gives_another_one(path: str) -> None:
    assert fingerprinted(BANK, "recipe").fingerprint != fingerprinted(with_change(BANK, path), "recipe").fingerprint


def test_so_does_another_recipe() -> None:
    assert fingerprinted(BANK, "recipe").fingerprint != fingerprinted(BANK, "other recipe").fingerprint


def test_it_is_a_sha_256_and_the_one_that_the_bank_had_does_not_matter() -> None:
    given = fingerprinted(BANK, "recipe")

    assert re.fullmatch(r"[0-9a-f]{64}", given.fingerprint)
    assert fingerprinted(given, "recipe").fingerprint == given.fingerprint
    assert given.series is BANK.series


def test_the_last_digits_of_a_number_depend_on_the_processor_and_do_not_matter() -> None:
    def nearly(bank: ScenarioBank, change: float) -> ScenarioBank:
        return replace(bank, series=replace(bank.series, load_kw=bank.series.load_kw + change))

    same = {fingerprinted(nearly(BANK, change), "recipe").fingerprint for change in (0.0, 1e-9, -1e-9)}  # also -0.0

    assert len(same) == 1
