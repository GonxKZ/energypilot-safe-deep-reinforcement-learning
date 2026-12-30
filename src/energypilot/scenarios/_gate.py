"""The lock of the test split. ``sealed`` is the last step of whoever builds a bank, so nobody sees that split by accident."""

import json
import shlex
import subprocess  # nosec B404 # only to ask git, in _git
import sys
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np

from energypilot.contracts.scenario import ScenarioBank

type Purpose = Literal["check", "final"]

SELECTION = Path("results/final/selection.json")  # everything that was chosen: it has to be in a commit before the end
OPENINGS = SELECTION.with_name("openings.jsonl")

_open: ContextVar[Purpose | None] = ContextVar("open", default=None)  # not a global: other threads keep it closed


class ClosedSplit(PermissionError):
    """Somebody asked for the test split before its time."""


@contextmanager
def test_split_open(purpose: Purpose) -> Generator[None]:
    """Let banks of the test split be built inside the block.

    With "check" they come without prices, so nobody can score a control with them. With "final" they come whole, but only
    if the selection is in a commit, and every opening is written down.
    """
    if purpose not in ("check", "final"):
        raise ValueError(f"{purpose!r} is neither 'check' nor 'final'")
    if purpose == "final":
        _write_down()
    before = _open.set(purpose)
    try:
        yield
    finally:
        _open.reset(before)


def sealed(bank: ScenarioBank) -> ScenarioBank:
    """The bank, unless it belongs to the test split and nobody has opened it."""
    if bank.split != "test":
        return bank
    match _open.get():
        case "final":
            return bank
        case "check":
            return replace(
                bank,
                series=replace(
                    bank.series, buy=np.full_like(bank.series.buy, np.nan), sell=np.full_like(bank.series.sell, np.nan)
                ),
                batteries=replace(bank.batteries, wear_price=np.full_like(bank.batteries.wear_price, np.nan)),
                peak_price=np.full_like(bank.peak_price, np.nan),
            )
        case None:
            raise ClosedSplit(
                f"{bank.name} belongs to the test split, which is looked at once, at the end. `energypilot study final` opens it "
                f"when everything is already chosen and {SELECTION} is in a commit. To check its shape, without its prices, "
                'build it inside `with test_split_open("check"):`'
            )


def _write_down() -> None:
    """Leave a line with this opening. Without a selection in a commit there is none."""
    known = _git("ls-files", "--error-unmatch", str(SELECTION)) is not None
    if not known or _git("status", "--porcelain", "--", str(SELECTION)) != "":
        raise ClosedSplit(f"commit {SELECTION}, with everything that was chosen, before opening the test split")
    line = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "HEAD"),
        "reason": shlex.join(["energypilot", *sys.argv[1:]]),
    }
    with OPENINGS.open("a", encoding="utf-8") as file:
        file.write(json.dumps(line, ensure_ascii=False) + "\n")


def _git(*arguments: str) -> str | None:
    try:
        # The arguments are written in this file and no shell reads them. Where git is depends on the machine.
        done = subprocess.run(["git", *arguments], capture_output=True, text=True, check=True)  # nosec B603 B607
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()
