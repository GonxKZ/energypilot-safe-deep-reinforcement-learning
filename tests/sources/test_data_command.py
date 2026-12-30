"""``energypilot data``, as whoever has just cloned the repository would use it."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.conftest import Offer, Run
from tests.sources.conftest import Publish
from tests.sources.server import Answer, Shelf

HOMES, SUN, CARS = b"home;kwh\n1;3,5\n", b"hour;sun\n12;0,8\n", b"car;kwh\n1;9\n"

SOURCE = """
from energypilot.registry import Component, Settings
from energypilot.sources.base import Download, SourceFile

SOURCE = Download(
    name={name!r}, files={files!r}, license="CC0 1.0 (https://example.org/{name})", citation="Somebody (2026): {name}"
)
COMPONENT = Component({name!r}, Settings, lambda _: SOURCE)
"""


@pytest.fixture(autouse=True)
def data(offer: Offer, publish: Publish, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The folder of the data, still empty, with two sources that are the only ones there are."""
    offer("sources", "homes.py", SOURCE.format(name="homes", files=(publish("homes.csv", HOMES), publish("sun.csv", SUN))))
    offer("sources", "cars.py", SOURCE.format(name="cars", files=(publish("cars.csv", CARS),)))
    monkeypatch.setattr("energypilot.sources.__path__", [str(tmp_path / "offered" / "sources")])
    monkeypatch.setenv("ENERGYPILOT_DATA", str(tmp_path / "data"))
    return tmp_path / "data"


def files(folder: Path) -> set[str]:
    return {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()}


def test_each_source_goes_to_its_own_folder_and_says_its_terms(run: Run, data: Path) -> None:
    assert run("data", "fetch") == (
        0,
        f"cars: 1 file, 0.0 MB, to {data / 'cars'}\n"
        "  licence  CC0 1.0 (https://example.org/cars)\n"
        "  to cite  Somebody (2026): cars\n"
        f"homes: 2 files, 0.0 MB, to {data / 'homes'}\n"
        "  licence  CC0 1.0 (https://example.org/homes)\n"
        "  to cite  Somebody (2026): homes\n",
        "",
    )
    assert files(data) == {"cars/cars.csv", "homes/homes.csv", "homes/sun.csv"}


def test_what_was_brought_is_right(run: Run, data: Path) -> None:
    run("data", "fetch")

    assert run("data", "verify") == (
        0,
        f"cars: 1 file in {data / 'cars'}, as published\nhomes: 2 files in {data / 'homes'}, as published\n",
        "",
    )


def test_a_byte_that_changed_ends_with_1_the_file_and_what_to_do(run: Run, data: Path) -> None:
    run("data", "fetch")
    damaged = HOMES.replace(b"3,5", b"3,6")
    (data / "homes" / "homes.csv").write_bytes(damaged)

    assert run("data", "verify") == (
        1,
        f"cars: 1 file in {data / 'cars'}, as published\n",
        f"error: {data / 'homes' / 'homes.csv'} is not the file that was published: "
        f"its SHA-256 is {hashlib.sha256(damaged).hexdigest()} and has to be {hashlib.sha256(HOMES).hexdigest()}\n"
        "To put it right: energypilot data fetch homes\n",
    )

    assert run("data", "fetch", "homes")[0] == 0
    assert run("data", "verify")[0] == 0


def test_nothing_is_right_before_bringing_it(run: Run, data: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "other disk"

    code, told, errors = run("data", "verify", "--output", str(elsewhere))

    assert (code, told) == (1, "")
    assert errors.splitlines() == [
        f"error: {elsewhere / 'cars' / 'cars.csv'} is missing",
        f"{elsewhere / 'homes' / 'homes.csv'} is missing",
        f"{elsewhere / 'homes' / 'sun.csv'} is missing",
        f"To put it right: energypilot data fetch cars homes --output '{elsewhere}'",
    ]


def test_a_source_with_many_faults_does_not_fill_the_screen(run: Run, offer: Offer, publish: Publish, data: Path) -> None:
    many = tuple(publish(f"{number}.csv", b"%d" % number) for number in range(8))
    offer("sources", "many.py", SOURCE.format(name="many", files=many))

    errors = run("data", "verify", "many")[2].splitlines()

    assert errors[-3:] == [
        f"{data / 'many' / '4.csv'} is missing",
        f"and 3 more files of {data / 'many'}",
        "To put it right: energypilot data fetch many",
    ]
    assert len(errors) == 7


@pytest.mark.parametrize("words", [["homes"], ["homes", "homes"], ["--config", "needed.yaml"]])
def test_only_what_is_asked_for(run: Run, data: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, words: list[str]) -> None:
    monkeypatch.chdir(tmp_path)
    Path("needed.yaml").write_text("sources: [{ name: homes }]\n")

    assert run("data", "fetch", *words)[0] == 0
    assert files(data) == {"homes/homes.csv", "homes/sun.csv"}


@pytest.mark.parametrize("command", ["fetch", "verify"])
def test_a_source_that_does_not_exist_ends_with_2(run: Run, web: Shelf, command: str) -> None:
    code, told, errors = run("data", command, "homes", "dogs")

    assert (code, told, web.asked) == (2, "", [])
    assert errors == "error: energypilot.sources has no component called 'dogs'; it has cars, homes\n"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("sources: [{ name: homes }, { name: dogs }]", "sources[1].name: energypilot.sources has no component called 'dogs'"),
        ("sources: [{ name: homes, settings: { year: 2 } }]", "sources[0].settings.year: unknown key"),
        ("sources: []", "sources: Tuple should have at least 1 item"),
        ("source: homes", "source: unknown key"),
    ],
)
def test_a_wrong_file_ends_with_2_and_the_key(run: Run, tmp_path: Path, text: str, reason: str) -> None:
    config = tmp_path / "needed.yaml"
    config.write_text(text)

    code, _, errors = run("data", "verify", "--config", str(config))

    assert code == 2
    assert f"{config}: {reason}" in errors


def test_names_and_a_file_at_once_are_a_mistake(run: Run, tmp_path: Path) -> None:
    config = tmp_path / "needed.yaml"
    config.write_text("sources: [{ name: homes }]")

    assert run("data", "fetch", "cars", "--config", str(config)) == (
        2,
        "",
        "error: write the sources after the command or in the file of --config, not in both\n",
    )


def test_a_cut_ends_with_1_and_going_on_brings_only_the_rest(run: Run, data: Path, web: Shelf) -> None:
    web.answers["/sun.csv"] = [Answer(status=503)] * 3 + [Answer(SUN)]

    code, _, errors = run("data", "fetch")

    assert code == 1
    assert errors == f"error: {web.address}/sun.csv: HTTP Error 503: Service Unavailable\n"
    assert files(data) == {"cars/cars.csv", "homes/homes.csv"}

    web.asked.clear()
    assert run("data", "fetch")[0] == 0
    assert web.paths() == ["/sun.csv"]
    assert run("data", "verify")[0] == 0


def test_the_help_tells_both_orders(run: Run) -> None:
    help_of: Callable[..., str] = lambda *words: run(*words, "--help")[1]  # noqa: E731 # it reads better in line

    assert "data" in help_of()
    assert {"fetch", "verify"} <= set(help_of("data").split())
    for command in ("fetch", "verify"):
        told = help_of("data", command)
        assert f"energypilot data {command} [OPTIONS] [SOURCE]..." in told
        for meaning in ("Only these sources.", "File that names them", "Folder of the data."):
            assert meaning in told
