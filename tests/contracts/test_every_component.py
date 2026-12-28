"""Every component that exists fulfils its contract, also those that somebody adds tomorrow."""

import pytest

from energypilot.registry import FOLDERS
from tests.conftest import Offer
from tests.contracts.every_component import CHECKS, cases, verify


@pytest.mark.parametrize(("folder", "name"), cases())
def test_it_fulfils_its_contract(folder: str, name: str) -> None:
    verify(folder, name)


def test_every_folder_of_components_has_its_check() -> None:
    assert set(CHECKS) == set(FOLDERS)


def test_a_new_file_is_checked_without_touching_a_test(offer: Offer) -> None:
    offer(
        "controllers",
        "sleepy.py",
        """
import numpy as np
from dataclasses import replace
from energypilot.controllers.idle import Idle
from energypilot.registry import Component, Settings

class Sleepy(Idle):
    name = "sleepy"

    def act(self, view):
        return replace(super().act(view), trusted=np.ones(1, np.bool_))

COMPONENT = Component("sleepy", Settings, lambda _: Sleepy())
""",
    )

    assert ("controllers", "sleepy") in cases()
    with pytest.raises(AssertionError, match=r"trusted has the shape \(1,\)"):
        verify("controllers", "sleepy")


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("def build(_): raise MissingData('homes.csv is missing')", "controllers/absent: homes.csv is missing"),
        ("class Settings(Settings):\n    run: str\ndef build(_): pass", "controllers/absent needs a value for run"),
    ],
)
def test_what_cannot_be_built_here_is_skipped_by_its_name(offer: Offer, code: str, reason: str) -> None:
    lines = ("from energypilot.registry import *", code, "COMPONENT = Component('absent', Settings, build)")
    offer("controllers", "absent.py", "\n".join(lines))

    with pytest.raises(pytest.skip.Exception, match=reason):
        verify("controllers", "absent")
