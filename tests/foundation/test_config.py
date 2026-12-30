"""A configuration is checked before anything runs, and the message says where to look."""

from datetime import date
from pathlib import Path
from typing import Annotated

import pytest
from hypothesis import given
from hypothesis import strategies as st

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
        pytest.param("controllers: []\nseed: true", "seed: Input should be a valid integer", id="true is not 1"),
        pytest.param('controllers: []\nseed: "7"', "seed: Input should be a valid integer", id="a text is not a number"),
        pytest.param("seed: 1", "controllers: Field required", id="missing key"),
        pytest.param('controllers: []\n"a\\nb": 1', r"a\nb: unknown key", id="a key of two lines"),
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


def bomb(levels: int) -> str:
    """A few lines of YAML that stand for nine to the power of ``levels`` values."""
    lines = ["l0: &l0 [x, x, x, x, x, x, x, x, x]"]
    lines += [f"l{n}: &l{n} [{', '.join([f'*l{n - 1}'] * 9)}]" for n in range(1, levels)]
    return "\n".join(lines)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param("seed: !!python/object/apply:os.system [ls]", "1:7: could not determine a constructor", id="a command"),
        pytest.param(bomb(30), "it has too many values, counting every use of its aliases", id="aliases that multiply"),
        pytest.param(bomb(5) + "\nseed: !!pairs [? [*l4, *l4] : 1]", "it has too many values", id="aliases inside a key"),
        pytest.param("seed: &again [*again]", "its values are nested too deep", id="a list inside itself"),
        pytest.param("seed: " + "[" * 5000 + "]" * 5000, "its values are nested too deep", id="nested without end"),
        pytest.param("seed: " + "[" * 150 + "]" * 150, "its values are nested too deep", id="more than JSON can hold"),
        pytest.param("seed: " + "9" * 5000, "1:7: '999999999999...9999999999999' is not a valid int", id="an endless number"),
        pytest.param("seed: 2026-02-30", "1:7: '2026-02-30' is not a valid timestamp", id="a day that does not exist"),
        pytest.param("seed: !!timestamp x", "1:7: 'x' is not a valid timestamp", id="a date that is not one"),
        pytest.param("seed: !!timestamp {=: 1}", "1:7: this is not a valid timestamp", id="a date that is not even a text"),
        pytest.param("seed: !!bool maybe", "1:7: 'maybe' is not a valid bool", id="neither true nor false"),
        pytest.param("seed: 1\nx: [!!int '']", "2:5: '' is not a valid int", id="a number without digits"),
        pytest.param("? !!float '_'\n: 1", "1:3: '_' is not a valid float", id="nor in a key"),
        pytest.param(r'seed: "\UFFFFFFFF"', "Python int too large", id="a character that does not exist"),
        pytest.param(r'seed: "\U00110000"', "chr() arg not in range", id="nor the one after the last"),
        pytest.param(r'seed: "\ud800"', "it has a text with characters that do not exist", id="half a character"),
        pytest.param("seed: !!binary /w==", "it has a text with characters that do not exist", id="bytes that are not text"),
        pytest.param("? [seed]\n: 1", "1:3: found unhashable key", id="a list as a key"),
    ],
)
def test_a_file_written_to_do_harm_is_refused_like_any_other(written: Path, text: str, message: str) -> None:
    assert refused(written, text).startswith(message)


KINDS = ("", "!!null", "!!bool", "!!int", "!!float", "!!timestamp", "!!binary", "!!omap", "!!pairs", "!!set", "!!str", "!!seq")
ODD = ("[1]", "{a: 1}", "{=: 1}", "[{a: 1}]", "1:2:3", "/w==", r'"\ud800"', "2026-01-01")


@given(kind=st.sampled_from(KINDS), value=st.text(max_size=12) | st.sampled_from(ODD))
def test_whatever_a_file_says_it_is_read_or_refused_by_its_name(
    tmp_path_factory: pytest.TempPathFactory, kind: str, value: str
) -> None:
    file, told = tmp_path_factory.getbasetemp() / "anything.yaml", ""
    file.write_text(f"controllers: []\nseed: {kind} {value}", encoding="utf-8")

    try:
        load(file, Match)
    except ConfigError as error:
        told = str(error)

    assert not told or told.startswith(f"{file}:")


def test_a_component_that_does_not_exist_is_told_with_those_that_do(written: Path) -> None:
    assert "'mpv'" in refused(written, "controllers: [{ name: mpv }]")
    assert all(name in refused(written, "controllers: [{ name: mpv }]") for name in ("idle", "self-consumption"))


def test_every_mistake_is_told_at_once(written: Path) -> None:
    told = refused(written, "controllers: [{ name: nobody }, { name: self-consumption, settings: { charge: 3 } }]\nsed: 1")

    assert [line.partition(":")[0] for line in told.splitlines()] == [
        "controllers[0].name",
        "controllers[1].settings.charge",
        "sed",
    ]


def test_a_file_that_cannot_be_read_is_told_by_its_name(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as error:
        load(tmp_path / "nothing.yaml", Match)
    assert str(error.value) == f"{tmp_path}/nothing.yaml: No such file or directory"

    with pytest.raises(ConfigError) as error:
        load(tmp_path, Match)
    assert str(error.value) == f"{tmp_path}: Is a directory"

    (tmp_path / "old.yaml").write_bytes("home: Peñíscola".encode("latin-1"))
    with pytest.raises(ConfigError, match=r"old\.yaml: 'utf-8' codec can't decode"):
        load(tmp_path / "old.yaml", Match)


class Nicknamed(Choice):
    nickname: str = "nobody"


class Team(Settings):
    players: tuple[Annotated[Nicknamed, offered_by("energypilot.controllers")], ...]


def test_what_a_command_adds_to_a_component_is_kept(written: Path) -> None:
    written.write_text("players: [{ name: self-consumption, nickname: lazy }]")

    (player,) = load(written, Team).players

    assert player == Nicknamed(name="self-consumption", nickname="lazy", settings={"charge": "even"})


def test_a_file_can_hold_a_single_component(written: Path) -> None:
    written.write_text("name: self-consumption\nsettings: { charge: flat-out }")
    assert load_choice(written, "energypilot.controllers") == Choice(name="self-consumption", settings={"charge": "flat-out"})

    written.write_text("name: self-consumption\nsettings: { charge: slow }")
    with pytest.raises(ConfigError, match=r"match\.yaml: settings\.charge: Input should be"):
        load_choice(written, "energypilot.controllers")


PRICED = """
from energypilot.registry import Component, Settings

class Priced(Settings):
    price: float = 1.0

COMPONENT = Component("priced", Priced, lambda settings: settings.price)
"""


def test_an_infinite_setting_is_told_by_the_path_of_its_key(written: Path, offer: Offer) -> None:
    offer("controllers", "priced.py", PRICED)

    told = refused(written, "controllers: [{ name: priced, settings: { price: .inf } }]")

    assert told == "controllers[0].settings.price: Input should be a finite number"


@pytest.mark.parametrize(
    ("written_as", "price"),
    [("3e-4", 0.0003), ("3E-4", 0.0003), ("+3e-04", 0.0003), (".3e-3", 0.0003), ("3.e2", 300.0), ("-.5", -0.5), ("7", 7.0)],
)
def test_a_number_can_be_written_as_everybody_does(written: Path, offer: Offer, written_as: str, price: float) -> None:
    """YAML 1.1, the one that PyYAML reads, takes 3e-4 for a text. Whoever writes the pace of a learner does not."""
    offer("controllers", "priced.py", PRICED)
    written.write_text(f"controllers: [{{ name: priced, settings: {{ price: {written_as} }} }}]")

    assert load(written, Match).controllers[0].settings == {"price": price}


def test_but_not_between_quotes(written: Path, offer: Offer) -> None:
    offer("controllers", "priced.py", PRICED)

    told = refused(written, 'controllers: [{ name: priced, settings: { price: "3e-4" } }]')

    assert told == "controllers[0].settings.price: Input should be a valid number"


DATED = """
from datetime import date
from energypilot.registry import Component, Settings

class Dated(Settings):
    first_day: date

COMPONENT = Component("dated", Dated, lambda settings: settings.first_day)
"""


def test_a_date_needs_no_quotes(written: Path, offer: Offer) -> None:
    offer("controllers", "dated.py", DATED)
    dated = "{ name: dated, settings: { first_day: 2026-02-01 } }"

    written.write_text(f"controllers: [{dated}]")
    assert load(written, Match).controllers[0].settings == {"first_day": "2026-02-01"}

    written.write_text(dated)
    assert load_choice(written, "energypilot.controllers").make("energypilot.controllers") == date(2026, 2, 1)


def test_folders_come_from_the_environment_or_stay_under_the_working_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENERGYPILOT_DATA", "/somewhere/data")
    monkeypatch.setenv("ENERGYPILOT_RUNS", "/somewhere/runs")
    assert (data_folder(), runs_folder()) == (Path("/somewhere/data"), Path("/somewhere/runs"))

    monkeypatch.delenv("ENERGYPILOT_DATA")
    monkeypatch.setenv("ENERGYPILOT_RUNS", "")
    assert (data_folder(), runs_folder()) == (Path("data"), Path("runs"))
