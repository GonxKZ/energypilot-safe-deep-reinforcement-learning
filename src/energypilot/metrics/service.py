"""Whether cars, appliances and homes got their energy. What was out of reach since the arrival is counted apart."""

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import ENERGY, SHARE, Indicator, lived, offer, ratio, weekly
from energypilot.outcomes.budgets import ServiceBudgets

ENOUGH_KWH = 0.01  # who leaves with this much less got what was asked for


def _missed_kwh(trace: StepRecord) -> Floats:
    return ServiceBudgets().costs(trace)[..., 0]


def _missed(trace: StepRecord, bank: ScenarioBank) -> Floats:
    return weekly(trace, _missed_kwh(trace))


def _departures_met(trace: StepRecord, bank: ScenarioBank) -> Floats:
    f = trace.flows
    possible = f.departed & (f.impossible_kwh <= ENOUGH_KWH)
    met = possible & (f.missing_kwh <= ENOUGH_KWH)
    return ratio(met.sum((0, 2, 3)).astype(np.float64), possible.sum((0, 2, 3)).astype(np.float64))


def _served(trace: StepRecord, bank: ScenarioBank) -> Floats:
    """Energy given over energy given and missed. A device counts what it stores, which is also what it misses."""
    f, efficiency = trace.flows, bank.devices.efficiency[trace.flows.scenario]
    device_kw = f.unit_kw[..., 1:]
    stored_kw = np.where(device_kw > 0, device_kw * efficiency, device_kw / efficiency).sum(-1)
    given = lived(trace, f.step_hours * (f.load_kw + stored_kw) - f.unserved_kwh).sum((0, 2))
    missed = _missed_kwh(trace).sum((0, 2))
    return ratio(given, given + missed)


def _impossible(trace: StepRecord, bank: ScenarioBank) -> Floats:
    return weekly(trace, trace.flows.impossible_kwh.sum(-1))


COMPONENTS = (
    offer(Indicator("service_kwh", ENERGY, "lower", _missed)),
    offer(Indicator("departures_met", SHARE, "higher", _departures_met)),
    offer(Indicator("served", SHARE, "higher", _served)),
    offer(Indicator("impossible_kwh", ENERGY, "lower", _impossible)),
)
