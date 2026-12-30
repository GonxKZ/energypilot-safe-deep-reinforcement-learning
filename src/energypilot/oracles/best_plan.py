"""The best plan anybody knows: the cheapest of two that have already been carried out on the exact physics.

One is ``window-lp``, followed. The other is what the predictive control does with a perfect forecast. As both can be done,
this is not the least cost there can be, but nobody has shown a lower one.
"""

import numpy as np
from pydantic import PositiveInt

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Controller, Oracle, Plan
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.controllers.follow import Follow
from energypilot.controllers.mpc import Mpc, MpcSettings
from energypilot.oracles.window_lp import WindowLp, WindowLpSettings
from energypilot.outcomes.bill import bill
from energypilot.outcomes.budgets import ServiceBudgets
from energypilot.registry import Component, Settings


class BestPlanSettings(Settings):
    most_days: PositiveInt = 31  # a longer window does not go to window-lp, which would take hours


class BestPlan:
    name = "best-plan"

    def __init__(self, settings: BestPlanSettings) -> None:
        self._settings = settings

    def solve(self, bank: ScenarioBank) -> Plan:
        from energypilot.forecasting.perfect import Perfect
        from energypilot.safety.boxes import Boxes
        from energypilot.simulation.batch import BatchSimulator
        from energypilot.simulation.episode import run_episodes

        rivals: list[Controller] = [Mpc(MpcSettings())]
        days = (bank.last_row - bank.first_row).max() * bank.step_hours / 24
        if days <= self._settings.most_days:
            bound = WindowLp(WindowLpSettings())
            rivals.append(Follow(bound.solve(bank), bound.name))
        forecast = Perfect(bank)
        done = [run_episodes(BatchSimulator(bank, forecast, len(bank.ids)), rival, Boxes()) for rival in rivals]
        best: Ints = np.argmin([_dearness(trace, bank) for trace in done], 0)

        shape = (*bank.series.load_kw.shape, 1 + len(bank.devices.kind))
        power, stored, objective = np.zeros(shape), np.zeros(shape), np.zeros(len(bank.ids))
        for g, chosen in enumerate(best):
            trace = done[int(chosen)]
            flows, live = trace.flows, trace.flows.live[:, g]
            rows = flows.row[live, g]
            power[g, rows] = flows.unit_kw[live, g]
            stored[g, rows, :, 0], stored[g, rows, :, 1:] = flows.battery_kwh[live, g], flows.device_kwh[live, g]
            objective[g] = bill(trace, bank)[g].sum()
        return Plan(power_kw=power, stored_kwh=stored, objective=objective)


def _dearness(trace: StepRecord, bank: ScenarioBank) -> Floats:
    """The bill of each community, [N], and what the plans themselves charge for the service that was not given."""
    missing, above = ServiceBudgets().costs(trace).sum((0, 2)).T
    prices = MpcSettings()
    return bill(trace, bank).sum(1) + prices.missing_price * missing + prices.excess_price * above


COMPONENT = Component("best-plan", BestPlanSettings, BestPlan)
_contract: type[Oracle] = BestPlan
