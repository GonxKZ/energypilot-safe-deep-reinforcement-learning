"""A component is a file: finding it, naming it and building it."""

import re
import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import pytest
from pydantic import Field, NonNegativeFloat, PositiveInt, ValidationError

from energypilot.registry import Choice, ComponentError, Settings, discover

COMPONENT = """
from energypilot.registry import Component, Settings

class Paint(Settings):
    coats: int = 1

COMPONENT = Component("{name}", Paint, lambda settings: ("{name}", settings.coats))
"""

FAMILY = """
COMPONENTS = (
    Component("light-orange", Settings, lambda _: "light"),
    Component("dark-orange", Settings, lambda _: "dark"),
)
del COMPONENT
"""


@pytest.fixture
def shop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An empty package called ``shop`` that disappears after the test."""
    folder = tmp_path / "shop"
    folder.mkdir()
    (folder / "__init__.py").touch()
    monkeypatch.syspath_prepend(tmp_path)  # pyright: ignore[reportUnknownMemberType]
    yield folder
    for name in [name for name in sys.modules if name.partition(".")[0] == "shop"]:
        del sys.modules[name]


def test_every_public_module_with_a_component_is_found(shop: Path) -> None:
    (shop / "red.py").write_text(COMPONENT.format(name="red"))
    (shop / "dark_blue.py").write_text(COMPONENT.format(name="dark-blue"))
    (shop / "_mixer.py").write_text(COMPONENT.format(name="mixer"))
    (shop / "prices.py").write_text("PRICE = 3")

    assert sorted(discover("shop")) == ["dark-blue", "red"]


def test_the_component_is_built_with_its_validated_settings(shop: Path) -> None:
    (shop / "red.py").write_text(COMPONENT.format(name="red"))
    red = discover("shop")["red"]

    assert red.make({}) == ("red", 1)
    assert red.make({"coats": 2}) == ("red", 2)
    with pytest.raises(ValidationError, match="gloss"):
        red.make({"gloss": True})


def test_two_components_with_the_same_name_are_an_error_that_names_both_files(shop: Path) -> None:
    (shop / "dark_red.py").write_text(COMPONENT.format(name="red"))
    (shop / "red.py").write_text(COMPONENT.format(name="red"))

    with pytest.raises(ComponentError, match=r"'red'.*dark_red\.py.*red\.py"):
        discover("shop")


def test_a_file_that_is_not_called_like_its_component_is_an_error(shop: Path) -> None:
    (shop / "blue.py").write_text(COMPONENT.format(name="dark-blue"))

    with pytest.raises(ComponentError, match=r"'dark-blue'.*blue\.py.*dark_blue\.py"):
        discover("shop")


def test_a_module_can_offer_a_whole_family(shop: Path) -> None:
    (shop / "warm.py").write_text(COMPONENT.format(name="red") + FAMILY)
    (shop / "red.py").write_text(COMPONENT.format(name="red"))

    assert list(discover("shop")) == ["red", "light-orange", "dark-orange"]
    assert Choice(name="dark-orange").make("shop") == "dark"


def test_a_name_that_a_family_repeats_is_an_error_that_names_both_files(shop: Path) -> None:
    (shop / "autumn.py").write_text(COMPONENT.format(name="red") + FAMILY)
    (shop / "dark_orange.py").write_text(COMPONENT.format(name="dark-orange"))

    with pytest.raises(ComponentError, match=r"'dark-orange'.*autumn\.py and dark_orange\.py"):
        discover("shop")


def test_a_choice_builds_the_component_it_names(shop: Path) -> None:
    (shop / "red.py").write_text(COMPONENT.format(name="red"))

    assert Choice(name="red", settings={"coats": 3}).make("shop") == ("red", 3)


def test_a_choice_of_something_that_does_not_exist_says_what_there_is(shop: Path) -> None:
    (shop / "red.py").write_text(COMPONENT.format(name="red"))
    (shop / "dark_blue.py").write_text(COMPONENT.format(name="dark-blue"))

    with pytest.raises(ValueError, match=r"shop has no component called 'green'; it has dark-blue, red"):
        Choice(name="green").make("shop")


def test_a_package_that_nobody_has_written_yet_offers_nothing(shop: Path) -> None:
    assert discover("shop.oracles") == {}
    with pytest.raises(ValueError, match=r"shop\.oracles has no component called 'plan'; it has none"):
        Choice(name="plan").make("shop.oracles")


def test_a_component_that_cannot_be_imported_is_not_hidden(shop: Path) -> None:
    (shop / "red.py").write_text("import a_library_that_nobody_installed")

    with pytest.raises(ModuleNotFoundError, match="a_library_that_nobody_installed"):
        discover("shop")


type Share = Annotated[float, Field(ge=0, le=1)]


class Price(Settings):
    per_kwh: float = 0.25


class Everything(Settings):
    """One field of each kind that a configuration can have."""

    days: PositiveInt = 1
    price: NonNegativeFloat | None = None
    share: Share = 0.5
    limits: tuple[float, ...] = ()
    prices: tuple[Price, ...] = ()
    named: dict[str, int] = Field(default_factory=dict[str, int])
    minutes: Literal[15, 60] = 60
    quiet: bool = False
    folder: Path = Path()
    first_day: date = date(2026, 1, 1)


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ({"days": True}, "days"),
        ({"days": "7"}, "days"),
        ({"days": 7.0}, "days"),
        ({"price": False}, "price"),
        ({"price": "3.5"}, "price"),
        ({"share": True}, "share"),
        ({"share": "0.3"}, "share"),
        ({"limits": [1, "2"]}, "limits.1"),
        ({"prices": [{}, {"per_kwh": "0.3"}]}, "prices.1.per_kwh"),
        ({"named": {"a": True}}, "named.a"),
        ({"minutes": "60"}, "minutes"),
        ({"quiet": 1}, "quiet"),
        ({"quiet": "yes"}, "quiet"),
    ],
)
def test_a_setting_of_another_type_is_not_turned_into_what_it_should_be(raw: dict[str, Any], key: str) -> None:
    with pytest.raises(ValidationError, match=f"\n{re.escape(key)}\n") as error:
        Everything.from_raw(raw)

    assert error.value.error_count() == 1
    with pytest.raises(ValidationError):
        Everything.model_validate(raw)


def test_what_a_file_has_no_way_to_write_is_made_from_what_it_can() -> None:
    raw = {"price": 3, "limits": [1, 2.5], "prices": [{"per_kwh": 1}], "folder": "data/homes", "first_day": "2026-02-01"}

    read = Everything.from_raw(raw)

    assert read == Everything(
        price=3.0, limits=(1.0, 2.5), prices=(Price(per_kwh=1.0),), folder=Path("data/homes"), first_day=date(2026, 2, 1)
    )
    assert Everything.from_raw(read.model_dump(mode="json")) == read


@pytest.mark.parametrize("value", ["inf", "nan"])
def test_a_setting_is_always_a_finite_number(value: str) -> None:
    class Priced(Settings):
        price: float

    with pytest.raises(ValidationError, match="finite number"):
        Priced(price=float(value))
