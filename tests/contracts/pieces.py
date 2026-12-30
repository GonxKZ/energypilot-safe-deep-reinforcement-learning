"""The pieces that the checks play with: the invented community, the two simplest rules and the simplest safety layer."""

from dataclasses import replace
from typing import Any

import numpy as np

from energypilot.contracts.control import Controller, ForecasterFactory
from energypilot.contracts.safety import SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Start
from energypilot.registry import Choice
from energypilot.simulation.batch import BatchSimulator


def community(**settings: Any) -> ScenarioBank:
    """A dozen scenarios of two homes and two days, unless told otherwise."""
    chosen = {"scenarios": 12, "homes": 2, "days": 2} | settings
    bank: ScenarioBank = Choice(name="synthetic", settings=chosen).make("energypilot.scenarios")
    return bank


def lone_battery() -> ScenarioBank:
    """Homes with a battery of constant efficiency and nothing else: no devices, no limits and no charge for the peak."""
    bank = community(scenarios=2, homes=1, home_import_kw=None, community_import_kw=None, peak_price=0.0)
    flat = {"efficiency_curve": [[0.0, 1.0], [0.9, 0.9]], "charge_curve": [[0.0, 1.0], [1.0, 1.0]]}
    nobody = {name: np.zeros_like(getattr(bank.devices, name)) for name in ("plugged", "departs", "declared_rows")}
    nothing = {name: np.zeros_like(getattr(bank.devices, name)) for name in ("target_kwh", "reachable_kwh")}
    never = np.full_like(bank.devices.arrival_kwh, np.nan)
    return replace(
        bank,
        batteries=replace(bank.batteries, **{name: np.array(curve) for name, curve in flat.items()}),
        devices=replace(bank.devices, arrival_kwh=never, **nobody, **nothing),
    )


def rule(name: str) -> Controller:
    control: Controller = Choice(name=name).make("energypilot.controllers")
    return control


def boxes() -> SafetyLayer:
    layer: SafetyLayer = Choice(name="boxes").make("energypilot.safety")
    return layer


def simulate(bank: ScenarioBank, *, copies: int | None = None, forecaster: str = "persistence") -> BatchSimulator:
    """One copy per scenario, unless told otherwise. They hold nothing until someone places them."""
    factory: ForecasterFactory = Choice(name=forecaster).make("energypilot.forecasting")
    return BatchSimulator(bank, factory(bank), copies or len(bank.ids))


def started(bank: ScenarioBank) -> BatchSimulator:
    """One copy at the first row of every scenario."""
    simulator, copies = simulate(bank), np.arange(len(bank.ids))
    simulator.place(copies, Start(scenario=copies))
    return simulator
