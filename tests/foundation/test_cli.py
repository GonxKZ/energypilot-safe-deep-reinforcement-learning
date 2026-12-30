"""What a person sees when something goes wrong, and the codes that a script can trust."""

from pathlib import Path

import pytest

from tests.conftest import Offer, Run

BROKEN = """
from energypilot.registry import Component, MissingData, Settings

def build(settings):
    raise {error}

COMPONENT = Component("broken", Settings, build)
"""


@pytest.fixture
def match(tmp_path: Path) -> Path:
    path = tmp_path / "match.yaml"
    path.write_text("""
scenario: { name: broken }
forecaster: { name: persistence }
controllers: [{ name: idle }]
safety: { name: boxes }
""")
    return path


@pytest.mark.parametrize("command", ["demo", "components", "evaluate"])
def test_an_invalid_configuration_ends_with_2_and_the_path_of_the_key(run: Run, match: Path, command: str) -> None:
    code, told, errors = run(command, "--config", str(match))

    assert code == 2
    assert told == ""
    assert errors.startswith(
        f"error: {match}: scenario.name: energypilot.scenarios has no component called 'broken'; it has synthetic"
    )


def test_every_line_of_a_message_is_kept(run: Run, match: Path) -> None:
    match.write_text(match.read_text() + "sed: 1\n")

    assert len(run("evaluate", "--config", str(match))[2].splitlines()) == 2


def test_a_message_never_controls_the_terminal(run: Run, match: Path) -> None:
    match.write_text(match.read_text() + '"\\e]52;c;aGk=\\a": 1\n')  # what would write in the clipboard

    errors = run("evaluate", "--config", str(match))[2]

    assert errors.endswith(r": \x1b]52;c;aGk=\x07: unknown key" + "\n")


def test_missing_data_ends_with_1_and_says_how_to_get_them(run: Run, offer: Offer, match: Path) -> None:
    offer("scenarios", "broken.py", BROKEN.format(error="MissingData('data/x.csv is missing: run energypilot data fetch x')"))

    assert run("evaluate", "--config", str(match)) == (1, "", "error: data/x.csv is missing: run energypilot data fetch x\n")


LAZY = "from energypilot.registry import *\nCOMPONENT = Component({name!r}, Settings, lambda _: None)"


@pytest.mark.parametrize("words", [["demo"], ["components"], ["evaluate", "--config", "configs/demo.yaml"]])
def test_two_files_with_the_same_component_are_told_whatever_the_order(
    run: Run, offer: Offer, monkeypatch: pytest.MonkeyPatch, words: list[str]
) -> None:
    monkeypatch.chdir(Path(__file__).parents[2])
    offer("controllers", "lazy.py", LAZY.format(name="idle"))

    assert run(*words) == (1, "", "error: two components of energypilot.controllers are called 'idle': idle.py and lazy.py\n")


def test_a_component_in_a_file_with_another_name_does_not_spoil_the_help(run: Run, offer: Offer) -> None:
    offer("controllers", "lazy.py", LAZY.format(name="sleepy"))

    assert run("components") == (
        1,
        "",
        "error: the component 'sleepy' of energypilot.controllers is in lazy.py and has to be in sleepy.py\n",
    )
    assert run("--help")[0] == 0


def test_a_helper_next_to_the_commands_is_not_one_of_them(run: Run, offer: Offer) -> None:
    offer("commands", "_shared.py", "WEEK_HOURS = 168")
    offer("commands", "greet.py", "def register(app):\n    app.command('greet')(lambda: print('hello'))")

    code, told, _ = run("--help")

    assert code == 0
    assert "greet" in told
    assert "shared" not in told


def test_a_folder_that_cannot_be_written_ends_with_1_and_its_name(run: Run, tmp_path: Path) -> None:
    (tmp_path / "taken").write_text("this is a file")

    code, _, errors = run("demo", "--output", str(tmp_path / "taken"))

    assert code == 1
    assert str(tmp_path / "taken") in errors


def test_a_fault_of_the_program_keeps_its_traceback(run: Run, offer: Offer, match: Path) -> None:
    offer("scenarios", "broken.py", BROKEN.format(error="ZeroDivisionError('a bug')"))

    with pytest.raises(ZeroDivisionError, match="a bug"):
        run("evaluate", "--config", str(match))


@pytest.mark.parametrize("words", [["fly"], ["demo", "--fast"], ["evaluate"]])
def test_a_command_that_does_not_exist_ends_with_2(run: Run, words: list[str]) -> None:
    assert run(*words)[0] == 2


def test_the_help_tells_every_command(run: Run) -> None:
    code, told, _ = run("--help")

    assert code == 0
    for command in ("components", "demo", "evaluate"):
        assert command in told


@pytest.mark.parametrize("command", ["components", "demo", "evaluate"])
def test_every_command_takes_a_configuration_and_a_folder(run: Run, command: str) -> None:
    _, told, _ = run(command, "--help")

    assert "--config" in told
    assert "--output" in told
