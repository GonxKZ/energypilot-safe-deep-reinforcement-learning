"""Stand-ins for the pieces a test does not look at."""

import numpy as np

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Controller, Oracle, Order, Outlook, Plan, View
from energypilot.contracts.safety import SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.registry import Choice
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes


class NoForecast:
    """For simulators of physics alone. Whoever asks it about the future finds out that nobody should."""

    causal = True

    def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
        raise AssertionError("nothing in this test should need a forecast")


class Replay:
    """A bound that needs no solver: its plan is what a causal rule did."""

    name = "replay"

    def solve(self, bank: ScenarioBank) -> Plan:
        rule: Controller = Choice(name="self-consumption").make("energypilot.controllers")
        layer: SafetyLayer = Choice(name="boxes").make("energypilot.safety")
        done = run_episodes(BatchSimulator(bank, NoForecast(), len(bank.ids)), rule, layer).flows
        shape = (*bank.series.load_kw.shape, 1 + len(bank.devices.kind))
        power, stored = np.zeros(shape), np.zeros(shape)
        where = done.scenario[done.live], done.row[done.live]
        power[where] = done.unit_kw[done.live]
        stored[where] = np.concatenate([done.battery_kwh[..., None], done.device_kwh], -1)[done.live]
        return Plan(power_kw=power, stored_kwh=stored, objective=np.zeros(len(bank.ids)))


_oracle: type[Oracle] = Replay


class Scripted:
    """Asks every home for the same powers, written row by row: (battery, car) in kW."""

    name = "scripted"
    causal = True

    def __init__(self, script: list[tuple[float, float]]) -> None:
        self._script = script
        self._row = 0

    def reset(self, copies: Ints, seed: int) -> None:
        self._row = 0

    def act(self, view: View) -> Order:
        battery, car = self._script[self._row]
        self._row += 1
        power = np.full(view.batteries.stored_kwh.shape, battery)
        device = np.zeros(view.devices.plugged.shape)
        device[..., 0] = car
        return Order(battery_low_kw=power, battery_high_kw=power, device_kw=device, trusted=np.ones(view.row.shape, np.bool_))


_control: type[Controller] = Scripted
