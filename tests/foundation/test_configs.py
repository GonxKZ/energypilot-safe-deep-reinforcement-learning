"""Every file of ``configs/`` belongs to somebody and is valid, also those that somebody adds tomorrow."""

import importlib
import pkgutil
from pathlib import Path

import pytest

from energypilot import commands
from energypilot.commands.evaluate import Evaluation
from energypilot.config import ConfigError, load, load_choice
from energypilot.registry import Settings

CONFIGS = Path(__file__).parents[2] / "configs"
OF_COMPONENTS = ("scenarios", "controllers", "safety", "studies")  # each file is a component of the folder with that name


def declared() -> dict[str, type[Settings]]:
    """What the commands read, by the pattern of the files. Two commands may read the same if they agree on what it is."""
    found: dict[str, type[Settings]] = {}
    for module in pkgutil.iter_modules(commands.__path__):
        files: dict[str, type[Settings]] = getattr(importlib.import_module(f"{commands.__name__}.{module.name}"), "CONFIGS", {})
        for pattern, shape in files.items():
            assert found.setdefault(pattern, shape) is shape, f"two commands read {pattern} in a different way"
    return found


def check(file: Path, configs: Path) -> None:
    """Read a file as whoever it belongs to would do."""
    place = file.relative_to(configs)
    if place.suffix == ".yaml" and len(place.parts) == 2 and place.parts[0] in OF_COMPONENTS:
        load_choice(file, f"energypilot.{place.parts[0]}")
        return
    shapes = [
        shape for pattern, shape in declared().items() if len(place.parts) == len(Path(pattern).parts) and place.match(pattern)
    ]
    assert shapes, f"configs/{place} belongs to nobody: no command declares it in CONFIGS"
    for shape in shapes:
        load(file, shape)


FILES = [file for file in sorted(CONFIGS.rglob("*")) if file.is_file()]


@pytest.mark.parametrize("file", FILES, ids=lambda file: str(file.relative_to(CONFIGS)))
def test_the_file_is_valid(file: Path) -> None:
    check(file, CONFIGS)


@pytest.mark.parametrize(
    ("name", "changed"), [("example-free-peak", {"peak_price": 0.0}), ("example-limits", {"community_import_kw": 18.0})]
)
def test_each_condition_of_the_example_changes_one_thing(name: str, changed: dict[str, float]) -> None:
    usual, other = (load(CONFIGS / "evaluation" / f"{file}.yaml", Evaluation).model_dump() for file in ("example", name))

    assert other["title"] != usual["title"]
    assert other["scenario"]["settings"] == usual["scenario"]["settings"] | changed
    for one in (usual, other):
        del one["title"], one["scenario"]["settings"]
    assert other == usual


def test_there_are_files_to_check() -> None:
    assert CONFIGS / "demo.yaml" in FILES


@pytest.mark.parametrize("place", ["evaluation/night/demo.yaml", "other/demo.yaml", "notes.yaml", "evaluation/readme.md"])
def test_a_file_that_belongs_to_nobody_is_told(tmp_path: Path, place: str) -> None:
    file = tmp_path / place
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text((CONFIGS / "demo.yaml").read_text())

    with pytest.raises(AssertionError, match=f"configs/{place} belongs to nobody"):
        check(file, tmp_path)


def test_a_file_of_a_component_is_checked_with_the_folder_of_code_of_that_name(tmp_path: Path) -> None:
    file = tmp_path / "controllers" / "even.yaml"
    file.parent.mkdir()

    file.write_text("{ name: self-consumption, settings: { charge: even } }")
    check(file, tmp_path)

    file.write_text("{ name: boxes }")
    with pytest.raises(ConfigError, match=r"even\.yaml: name: energypilot\.controllers has no component called 'boxes'"):
        check(file, tmp_path)
