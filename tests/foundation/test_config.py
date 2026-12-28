"""A configuration is checked before anything runs, and the message says where to look."""

from pathlib import Path
from typing import Annotated

import pytest

from energypilot.config import ConfigError, data_folder, load, load_choice, offered_by, runs_folder
from energypilot.registry import Choice, Settings
from tests.conftest import Offer


class Match(Settings):
    controllers: list[Annotated[Choice, offered_by("energypilot.controllers")]]
    seed: int = 0


@pytest.fixture
def written(tmp_path: Path) -> Path:
    return tmp_path / "match.yaml"


def refused(file: Path, text: str) -> str:
    """The message for a file with that text, without the name of the file."""
    file.write_text(text)
    with pytest.raises(ConfigError) as error:
        load(file, Match)
    lines = str(error.value).splitlines()
    assert all(line.startswith(str(file)) for line in lines)
    return "\n".join(line.removeprefix(str(file)).lstrip(":").strip() for line in lines)


def test_a_component_comes_out_with_every_setting_even_those_nobody_wrote(written: Path) -> None:
    written.write_text("controllers: [{ name: idle }, { name: self-consumption }]")

    match = load(written, Match)

    assert match == Match(controllers=[Choice(name="idle"), Choice(name="self-consumption", settings={"charge": "even"})])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param("controllers: []\nsed: 1", "sed: unknown key", id="unknown key"),
        pytest.param("controllers: []\nseed: one", "seed: Input should be a valid integer", id="wrong type"),
        pytest.param("seed: 1", "controllers: Field required", id="missing key"),
        pytest.param("controllers: [{ name: idle, setting: {} }]", "controllers[0].setting: unknown key", id="in a list"),
        pytest.param(
            "controllers: [{ name: idle }, { name: self-consumption, settings: { charge: slow } }]",
            "controllers[1].settings.charge: Input should be 'even' or 'flat-out'",
            id="wrong setting of a component",
        ),
        pytest.param(
            "controllers: [{ name: idle, settings: { charge: even } }]",
            "controllers[0].settings.charge: unknown key",
            id="setting that the component does not have",
        ),
        pytest.param(
            "controllers: [{ name: self_consumption }]", "controllers[0].name: energypilot.controllers has no", id="component"
        ),
        pytest.param("[1, 2]", "a file of settings has to be a mapping", id="a list"),
        pytest.param("", "a file of settings has to be a mapping", id="an empty file"),
        pytest.param("seed: 1\ncontrollers: [", "2:15: ", id="not YAML"),
        pytest.param("seed: \x01", "unacceptable character", id="not even text"),
        pytest.param("seed: 1\ncontrollers: []\nseed: 2", "3:1: the key 'seed' is written twice", id="repeated key"),
        pytest.param("controllers: [{ name: idle, name: idle }]", "1:29: the key 'name' is written twice", id="repeated inside"),
    ],
)
def test_the_message_says_what_is_wrong_and_where(written: Path, text: str, message: str) -> None:
    assert refused(written, text).startswith(message)


def test_a_component_that_does_not_exist_is_told_with_those_that_do(written: Path) -> None:
    assert "'mpv'" in refused(written, "controllers: [{ name: mpv }]")
    assert "idle, self-consumption" in refused(written, "controllers: [{ name: mpv }]")


def test_every_mistake_is_told_at_once(written: Path) -> None:
    told = refused(written, "controllers: [{ name: nobody }, { name: self-consumption, settings: { charge: 3 } }]\nsed: 1")

    assert [line.partition(":")[0] for line in told.splitlines()] == [
        "controllers[0].name",
        "controllers[1].settings.charge",
        "sed",
    ]


def test_a_file_that_is_not_there_is_told_by_its_name(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"nothing\.yaml.*No such file"):
        load(tmp_path / "nothing.yaml", Match)


def test_a_file_can_hold_a_single_component(written: Path) -> None:
    written.write_text("name: self-consumption\nsettings: { charge: flat-out }")
    assert load_choice(written, "energypilot.controllers") == Choice(name="self-consumption", settings={"charge": "flat-out"})

    written.write_text("name: self-consumption\nsettings: { charge: slow }")
    with pytest.raises(ConfigError, match=r"match\.yaml: settings\.charge: Input should be"):
        load_choice(written, "energypilot.controllers")


def test_two_files_with_the_same_component_are_told_from_the_command_line_too(written: Path, offer: Offer) -> None:
    offer("controllers", "lazy.py", "from energypilot.registry import *\nCOMPONENT = Component('idle', Settings, lambda _: None)")

    assert "two components of energypilot.controllers are called 'idle'" in refused(written, "controllers: [{ name: idle }]")


def test_folders_come_from_the_environment_or_stay_under_the_working_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENERGYPILOT_DATA", "/somewhere/data")
    monkeypatch.setenv("ENERGYPILOT_RUNS", "/somewhere/runs")
    assert (data_folder(), runs_folder()) == (Path("/somewhere/data"), Path("/somewhere/runs"))

    monkeypatch.delenv("ENERGYPILOT_DATA")
    monkeypatch.setenv("ENERGYPILOT_RUNS", "")
    assert (data_folder(), runs_folder()) == (Path("data"), Path("runs"))
