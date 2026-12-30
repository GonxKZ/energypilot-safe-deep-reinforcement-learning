"""Candidates for the tests, and controls that do not exist yet: networks, one for each seed, and a plan to follow."""

from typing import Any

from energypilot.evaluation.candidate import Candidate
from energypilot.registry import Choice

# In a learned control, a network is only how much it dares to charge from the grid.
MEMBERS = """
import numpy as np
from dataclasses import replace
from energypilot.controllers.idle import Idle
from energypilot.registry import Component, Settings

COPIES = []

class Networks(Settings):
    daring_kw: tuple[float, ...]

class Members(Idle):
    name = "members"

    def __init__(self, daring_kw):
        self._daring_kw = np.array(daring_kw)

    def reset(self, copies, seed):
        COPIES.append(copies.size)
        if copies.size % self._daring_kw.size:
            raise ValueError("the copies cannot be divided among the networks")

    def act(self, view):
        order, n = super().act(view), view.row.size
        mine = self._daring_kw[np.arange(n) * self._daring_kw.size // n][:, None]
        power = np.where(view.hour_of_day[:, None] < 6, mine, -mine) + 0 * order.battery_low_kw
        return replace(order, battery_low_kw=power, battery_high_kw=power)

COMPONENT = Component("members", Networks, lambda settings: Members(settings.daring_kw))
"""
REPLAY = """
from energypilot.registry import Component, Settings
from tests.contracts.doubles import Replay

COMPONENT = Component("replay", Settings, lambda _: Replay())
"""


def candidate(name: str, **changes: Any) -> Candidate:
    """A control with a forecast that repeats the day before and a filter that only knows the equipment."""
    settings = changes.pop("settings", {})
    usual: dict[str, Any] = {"method": name, "forecaster": Choice(name="persistence"), "safety": Choice(name="boxes")}
    return Candidate(control=Choice(name=name, settings=settings), **(usual | changes))
