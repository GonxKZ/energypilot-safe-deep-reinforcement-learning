"""A component is a file: finding it, naming it and building it."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from energypilot.registry import Choice, ComponentError, Settings, discover

COMPONENT = """
from energypilot.registry import Component, Settings

class Paint(Settings):
    coats: int = 1

COMPONENT = Component("{name}", Paint, lambda settings: ("{name}", settings.coats))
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


@pytest.mark.parametrize("value", ["inf", "nan"])
def test_a_setting_is_always_a_finite_number(value: str) -> None:
    class Priced(Settings):
        price: float

    with pytest.raises(ValidationError, match="finite number"):
        Priced(price=float(value))
