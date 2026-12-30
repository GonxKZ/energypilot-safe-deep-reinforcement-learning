"""The lock of the test split: closed for everybody, open without prices to check it and whole once, at the end."""

import json
import subprocess
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import pytest

from energypilot.contracts.scenario import ScenarioBank, Split
from energypilot.scenarios._gate import ClosedSplit, sealed
from energypilot.scenarios._gate import test_split_open as split_open  # with its own name, pytest would run it as a test
from tests.contracts.banks import still_bank

SELECTION = Path("results/final/selection.json")
OPENINGS = Path("results/final/openings.jsonl")


def bank(split: Split = "test") -> ScenarioBank:
    return replace(still_bank(), split=split, name="somewhere-e1")


def differences(one: Any, other: Any) -> set[str]:
    """Names of the arrays that are not the same in two records, also in those that are inside them."""
    found: set[str] = set()
    for field in fields(one):
        a, b = getattr(one, field.name), getattr(other, field.name)
        if hasattr(a, "__dataclass_fields__"):
            found |= differences(a, b)
        elif not np.all((a == b) | (a != a)):  # noqa: PLR0124 # only NaN differs from itself
            found.add(field.name)
    return found


@pytest.mark.parametrize("split", ["synthetic", "train", "validation"])
def test_whatever_is_not_for_the_test_passes_as_it_is(split: Split) -> None:
    built = bank(split)

    assert sealed(built) is built


def test_a_test_bank_is_refused_and_the_error_says_how_it_will_be_opened() -> None:
    with pytest.raises(ClosedSplit) as refused:
        sealed(bank())

    told = str(refused.value)
    assert told.startswith("somewhere-e1 belongs to the test split")
    assert "energypilot study final" in told
    assert "results/final/selection.json" in told
    assert 'test_split_open("check")' in told


def test_whoever_checks_it_gets_everything_but_the_prices() -> None:
    built = bank()

    with split_open("check"):
        shown = sealed(built)

    assert differences(built, shown) == {"buy", "sell", "peak_price", "wear_price"}
    for price in (shown.series.buy, shown.series.sell, shown.peak_price, shown.batteries.wear_price):
        assert np.isnan(price).all()
    assert np.isfinite(built.series.buy).all()  # the bank itself is not touched


def test_it_closes_again_even_if_something_fails() -> None:
    def fail_inside() -> None:
        with split_open("check"):
            raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        fail_inside()
    with pytest.raises(ClosedSplit):
        sealed(bank())


def test_opening_it_opens_nothing_for_whoever_works_at_the_same_time() -> None:
    refused: list[bool] = []

    def another() -> None:
        with pytest.raises(ClosedSplit):
            sealed(bank())
        refused.append(True)

    with split_open("check"):
        thread = Thread(target=another)
        thread.start()
        thread.join()

    assert refused == [True]


def test_a_purpose_that_does_not_exist_opens_nothing() -> None:
    purpose: Any = "peek"

    with pytest.raises(ValueError, match="'peek' is neither 'check' nor 'final'"), split_open(purpose):
        sealed(bank())


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository of its own, with a commit and without a selection."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.chdir(tmp_path)
    git("init", "--quiet")
    commit()
    SELECTION.parent.mkdir(parents=True)
    return tmp_path


def commit() -> str:
    git("add", ".")
    author = ("-c", "user.name=Nobody", "-c", "user.email=nobody@example.org")
    git(*author, "commit", "--quiet", "--allow-empty", "--message", "What there is")
    return git("rev-parse", "HEAD")


def write(text: str = '{"agent": "sac"}') -> None:
    SELECTION.write_text(text)


def it_stays_closed() -> bool:
    with pytest.raises(ClosedSplit, match=r"commit results/final/selection\.json, with everything that was chosen, before"):
        split_open("final").__enter__()
    return not OPENINGS.exists()


@pytest.mark.usefixtures("repository")
def test_the_end_needs_that_everything_chosen_is_in_a_commit() -> None:
    assert it_stays_closed()  # there is no file

    write()
    assert it_stays_closed()  # there is one, and git does not know it

    git("add", str(SELECTION))
    assert it_stays_closed()  # it is about to be in a commit

    commit()
    write('{"agent": "ppo"}')
    assert it_stays_closed()  # it is another one

    SELECTION.unlink()
    assert it_stays_closed()  # it is not there any more


def test_outside_a_repository_there_is_no_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    SELECTION.parent.mkdir(parents=True)
    write()

    assert it_stays_closed()


@pytest.mark.usefixtures("repository")
def test_the_end_gives_the_bank_whole_and_leaves_a_line_each_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["/usr/bin/energypilot", "study", "final", "--output", "my runs"])
    write()
    chosen_in = commit()
    built = bank()
    before = datetime.now().astimezone().replace(microsecond=0)

    for _ in range(2):  # the second time, the first line is a change without a commit, and that is no obstacle
        with split_open("final"):
            assert sealed(built) is built

    first, second = (json.loads(line) for line in OPENINGS.read_text().splitlines())
    for line in (first, second):
        assert line["commit"] == chosen_in
        assert line["reason"] == "energypilot study final --output 'my runs'"
        assert before <= datetime.fromisoformat(line["date"]) <= datetime.now().astimezone()
    with pytest.raises(ClosedSplit):
        sealed(built)
