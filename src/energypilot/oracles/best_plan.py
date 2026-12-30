"""The best plan anybody knows: the cheapest of two that have already been carried out on the exact physics.

One is ``window-lp``, followed. The other is what the predictive control does with a perfect forecast. As both can be done,
this is not the least cost there can be, but nobody has shown a lower one.
"""

import numpy as np
from pydantic import PositiveInt

from energypilot.contracts.arrays import Floats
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

        forecast = Perfect(bank)

        def carried_out(control: Controller) -> StepRecord:
            return run_episodes(BatchSimulator(bank, forecast, len(bank.ids)), control, Boxes())

        by_rows = carried_out(Mpc(MpcSettings()))
        best = _what_was_done(by_rows, bank)
        days = (bank.last_row - bank.first_row).max() * bank.step_hours / 24
        if days > self._settings.most_days:
            return best
        oracle = WindowLp(WindowLpSettings())
        whole = oracle.solve(bank)
        followed = carried_out(Follow(whole, oracle.name))
        wins = _dearness(followed, bank) < _dearness(by_rows, bank)
        # The plan itself and not what was done with it: whoever follows it again does exactly the same.
        best.power_kw[wins], best.stored_kwh[wins] = whole.power_kw[wins], whole.stored_kwh[wins]
        best.objective[wins] = bill(followed, bank)[wins].sum(1)
        return best


def _what_was_done(trace: StepRecord, bank: ScenarioBank) -> Plan:
    shape = (*bank.series.load_kw.shape, 1 + len(bank.devices.kind))
    power, stored, flows = np.zeros(shape), np.zeros(shape), trace.flows
    for g in range(len(bank.ids)):
        live = flows.live[:, g]
        rows = flows.row[live, g]
        power[g, rows] = flows.unit_kw[live, g]
        stored[g, rows, :, 0], stored[g, rows, :, 1:] = flows.battery_kwh[live, g], flows.device_kwh[live, g]
    return Plan(power_kw=power, stored_kwh=stored, objective=bill(trace, bank).sum(1))


def _dearness(trace: StepRecord, bank: ScenarioBank) -> Floats:
    """The bill of each community, [N], and what the plans themselves charge for the service that was not given."""
    missing, above = ServiceBudgets().costs(trace).sum((0, 2)).T
    prices = MpcSettings()
    return bill(trace, bank).sum(1) + prices.missing_price * missing + prices.excess_price * above


COMPONENT = Component("best-plan", BestPlanSettings, BestPlan)
_contract: type[Oracle] = BestPlan
