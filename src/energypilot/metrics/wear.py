"""How much the batteries of the homes are used up. Those of the cars belong to somebody else and only count in the bill."""

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.outcomes import Metric
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import MONEY, Indicator, lived, offer, ratio, weeks
from energypilot.registry import Component, Settings


class Replacement(Settings):
    price: float = 300.0  # for each kWh of capacity, as in the case study of the article


def _capacity_kwh(trace: StepRecord, bank: ScenarioBank) -> Floats:
    return bank.batteries.capacity_kwh[trace.flows.scenario[0]]


def _mean_of_batteries(values: Floats, capacity_kwh: Floats) -> Floats:
    """Mean over the homes that have a battery, [N, B] to [N]."""
    has = capacity_kwh > 0
    return ratio(np.where(has, values, 0.0).sum(-1), has.sum(-1).astype(np.float64))


def _cycles(trace: StepRecord, bank: ScenarioBank) -> Floats:
    f, capacity = trace.flows, _capacity_kwh(trace, bank)
    moved_kwh = lived(trace, f.step_hours * np.abs(f.unit_kw[..., 0])).sum(0)
    return _mean_of_batteries(ratio(moved_kwh, 2 * capacity), capacity) / weeks(trace)


def _spent(trace: StepRecord, bank: ScenarioBank) -> Floats:
    """Part of the life of every battery that the scenario takes, [N, B]. The trace has to begin where the bank says."""
    # Numba takes a while to load, and listing the components does not need it.
    from energypilot.metrics._rainflow import spent_life

    held, capacity = trace.flows.battery_kwh, _capacity_kwh(trace, bank)
    whole = np.concatenate([bank.batteries.start_kwh[trace.flows.scenario[0]][None], held])
    charge = np.divide(whole, capacity, out=np.zeros(whole.shape), where=capacity > 0)
    return spent_life(charge.reshape(charge.shape[0], -1)).reshape(capacity.shape)


def _life(trace: StepRecord, bank: ScenarioBank) -> Floats:
    return _mean_of_batteries(_spent(trace, bank), _capacity_kwh(trace, bank)) / weeks(trace)


def _life_cost(replacement: Replacement) -> Metric:
    def measure(trace: StepRecord, bank: ScenarioBank) -> Floats:
        lost_kwh = _spent(trace, bank) * _capacity_kwh(trace, bank)
        return replacement.price * lost_kwh.mean(-1) / weeks(trace)

    return Indicator("battery_life_cost", MONEY, "lower", measure)


COMPONENTS = (
    offer(Indicator("battery_cycles", "cycles per battery and week", "lower", _cycles)),
    offer(Indicator("battery_life", "share of its life per battery and week", "lower", _life)),
    Component("battery_life_cost", Replacement, _life_cost),
)
