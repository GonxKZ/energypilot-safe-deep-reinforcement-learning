"""Small scenes for the shield: a control that asks for what is written, and a fallback that is easy to recognise."""

from collections.abc import Callable
from typing import Any

import numpy as np

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Order, View
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.safety.shield import Shield, ShieldSettings
from energypilot.simulation.episode import run_episodes
from tests.contracts.doubles import Scripted
from tests.contracts.pieces import simulate

FIRST_ROW = 24  # of a ``still_bank`` of whole hours: before it there is a day of history
SPARE_KW = 0.25  # what the fallback charges the batteries with, which nobody else asks for


def shield(**settings: Any) -> Shield:
    return Shield(ShieldSettings(**settings))


class Asks:
    """The same order for every home. ``battery`` and ``trusted`` say what to ask for in each row, counted from the first."""

    name = "asks"
    causal = True

    def __init__(self, battery: Callable[[Ints], Any] = lambda _: 0.0, trusted: Callable[[Ints], Any] = lambda _: True) -> None:
        self._battery, self._trusted = battery, trusted

    def reset(self, copies: Ints, seed: int) -> None:
        pass

    def act(self, view: View) -> Order:
        row, homes = view.row - round(24 / view.step_hours), view.batteries.stored_kwh.shape
        power = np.broadcast_to(np.asarray(self._battery(row), np.float64), row.shape)[:, None] * np.ones(homes)
        return Order(
            battery_low_kw=power,
            battery_high_kw=power,
            device_kw=np.zeros(view.devices.plugged.shape),
            trusted=np.broadcast_to(np.asarray(self._trusted(row), np.bool_), row.shape),
        )


def in_rows(*rows: int, power: float, otherwise: float = 0.0) -> Callable[[Ints], Any]:
    """That power in those rows, and another one in the rest."""
    return lambda row: np.where(np.isin(row, rows), power, otherwise)


def guarded(bank: ScenarioBank, control: Any, layer: Shield, *, fallback: Any = None) -> StepRecord:
    """The trace of the whole bank with that control, with the fallback that charges a little unless another is given."""
    rows = int((bank.last_row - bank.first_row).max())
    return run_episodes(simulate(bank), control, layer, fallback=fallback or Scripted([(SPARE_KW, 0.0)] * rows))


def rows_of(layer: Shield, signal: str) -> list[int]:
    """When the alarms of that signal sounded, counted from the first row."""
    return [alarm.row - FIRST_ROW for alarm in layer.alarms if alarm.signal == signal]
