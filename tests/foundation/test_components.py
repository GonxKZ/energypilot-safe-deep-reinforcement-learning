"""``components`` lists what there is by reading the folders, so a new file is enough to be in the list."""

import json
from pathlib import Path

from energypilot.registry import FOLDERS, catalog
from tests.conftest import Offer, Run

LAZY = """
from energypilot.registry import Component, Settings

class Lazy(Settings):
    hours: int
    excuse: str = "siesta"

COMPONENT = Component("lazy-rule", Lazy, lambda settings: None)
"""


def test_the_list_has_every_component_with_its_settings(run: Run) -> None:
    code, told, _ = run("components")

    assert code == 0
    lines = {tuple(line.split()[:2]): line for line in told.splitlines()}
    assert "charge=even" in lines["controllers", "self-consumption"]
    assert "community_import_kw=14.0" in lines["scenarios", "synthetic"]
    assert {("forecasting", "persistence"), ("forecasting", "perfect"), ("safety", "boxes"), ("controllers", "idle")} < set(lines)


def test_a_new_file_is_in_the_list_without_touching_anything_else(run: Run, offer: Offer) -> None:
    assert "lazy-rule" not in run("components")[1]

    offer("controllers", "lazy_rule.py", LAZY)

    (line,) = [line for line in run("components")[1].splitlines() if "lazy-rule" in line]
    assert line.split() == ["controllers", "lazy-rule", "hours=?", "excuse=siesta"]


def test_so_is_the_first_file_of_a_folder_that_nobody_had_written(offer: Offer) -> None:
    offer("oracles", "lazy_rule.py", LAZY)

    assert "lazy-rule" in catalog()["oracles"]


def test_the_catalog_names_every_folder_even_those_that_nobody_has_written() -> None:
    assert list(catalog()) == list(FOLDERS)


def test_with_a_configuration_it_lists_only_what_that_uses(run: Run, tmp_path: Path) -> None:
    path = tmp_path / "match.yaml"
    path.write_text("""
scenario: { name: synthetic, settings: { days: 1 } }
forecaster: { name: perfect }
controllers: [{ name: idle }]
safety: { name: boxes }
""")

    code, told, _ = run("components", "--config", str(path))

    assert code == 0
    lines = {tuple(line.split()[:2]): line for line in told.splitlines()}
    assert set(lines) == {("scenarios", "synthetic"), ("forecasting", "perfect"), ("controllers", "idle"), ("safety", "boxes")}
    assert "days=1" in lines["scenarios", "synthetic"]
    assert "homes=4" in lines["scenarios", "synthetic"]


def test_the_pieces_that_only_one_control_uses_are_also_listed_and_once(run: Run, tmp_path: Path) -> None:
    path = tmp_path / "match.yaml"
    path.write_text("""
scenario: { name: synthetic }
forecaster: { name: persistence }
controllers:
  - { name: self-consumption }
  - { name: self-consumption, method: other, forecaster: { name: perfect }, fallback: { name: idle } }
safety: { name: boxes }
""")

    _, told, _ = run("components", "--config", str(path))

    assert [tuple(line.split()[:2]) for line in told.splitlines()] == [
        ("scenarios", "synthetic"),
        ("forecasting", "persistence"),
        ("forecasting", "perfect"),
        ("controllers", "self-consumption"),
        ("safety", "boxes"),
        ("controllers", "idle"),
    ]


def test_with_a_folder_it_leaves_the_list_there_as_json(run: Run, tmp_path: Path) -> None:
    code, _, _ = run("components", "--output", str(tmp_path / "lists"))

    assert code == 0
    saved = json.loads((tmp_path / "lists" / "components.json").read_text())
    assert {"folder": "controllers", "name": "self-consumption", "settings": {"charge": "even"}} in saved
