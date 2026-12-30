"""The best plan anybody knows: the cheapest of two that have already been carried out on the exact physics.

One is ``window-lp``, followed. The other is what the predictive control does with a perfect forecast. As both can be done,
this is not the least cost there can be, but nobody has shown a lower one.
"""

import numpy as np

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


class BestPlan:
    name = "best-plan"

    def solve(self, bank: ScenarioBank) -> Plan:
        from energypilot.forecasting.perfect import Perfect
        from energypilot.safety.boxes import Boxes
        from energypilot.simulation.batch import BatchSimulator
        from energypilot.simulation.episode import run_episodes
        from energypilot.simulation.kernel import interpolate

        forecast = Perfect(bank)

        def carried_out(control: Controller) -> StepRecord:
            return run_episodes(BatchSimulator(bank, forecast, len(bank.ids)), control, Boxes())

        oracle = WindowLp(WindowLpSettings())
        whole = oracle.solve(bank)
        followed, by_rows = carried_out(Follow(whole, oracle.name)), carried_out(Mpc(MpcSettings()))
        full_power_efficiency = interpolate(bank.batteries.efficiency_curve, 1.0) * bank.batteries.efficiency_scale
        best = _to_repeat(by_rows, bank, full_power_efficiency)
        wins = _dearness(followed, bank) < _dearness(by_rows, bank)
        best.power_kw[wins], best.stored_kwh[wins] = whole.power_kw[wins], whole.stored_kwh[wins]
        best.objective[wins] = bill(followed, bank)[wins].sum(1)
        return best


def _to_repeat(trace: StepRecord, bank: ScenarioBank, efficiency: Floats) -> Plan:
    """What was done, written for ``Follow`` to do the same again.

    ``Follow`` reckons as if a battery always lost what it loses at full power, with the round trip ``efficiency`` [G, B]. So
    it has to aim at the energy that such a battery would end each row with, and not at the one that this one really had.
    Only the last watt-hours of a battery that fills up slowly are different: a plan cannot ask for more than what fits.
    """
    flows, power, root = trace.flows, trace.flows.unit_kw, np.sqrt(efficiency)
    before = np.concatenate([bank.batteries.start_kwh[None], flows.battery_kwh[:-1]])
    aim = before + bank.step_hours * np.where(power[..., 0] > 0, power[..., 0] * root, power[..., 0] / root)
    ends = np.concatenate([np.clip(aim, 0.0, bank.batteries.capacity_kwh)[..., None], flows.device_kwh], -1)

    shape = (*bank.series.load_kw.shape, 1 + len(bank.devices.kind))
    plan = Plan(power_kw=np.zeros(shape), stored_kwh=np.zeros(shape), objective=bill(trace, bank).sum(1))
    t, g = np.nonzero(flows.live)
    plan.power_kw[g, flows.row[t, g]], plan.stored_kwh[g, flows.row[t, g]] = power[t, g], ends[t, g]
    return plan


def _dearness(trace: StepRecord, bank: ScenarioBank) -> Floats:
    """The bill of each community, [N], and what the plans themselves charge for the service that was not given."""
    missing, above = ServiceBudgets().costs(trace).sum((0, 2)).T
    prices = MpcSettings()
    return bill(trace, bank).sum(1) + prices.missing_price * missing + prices.excess_price * above


COMPONENT = Component("best-plan", Settings, lambda _: BestPlan())
_contract: type[Oracle] = BestPlan
