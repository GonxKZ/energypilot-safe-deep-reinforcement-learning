"""What the indicators share: how each one is described, and how rows and homes become one number per copy."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.outcomes import Metric
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.registry import Component, Settings

HOURS_OF_A_WEEK = 168
A_WATT = 1e-3  # kW. An excess or a correction below it is rounding

MONEY = "money per home and week"
ENERGY = "kWh per home and week"
SHARE = "share"

type Measure = Callable[[StepRecord, ScenarioBank], Floats]


@dataclass(frozen=True, slots=True)
class Indicator:
    name: str
    unit: str
    better: Literal["lower", "higher"]
    measure: Measure

    def __call__(self, trace: StepRecord, bank: ScenarioBank) -> Floats:
        return self.measure(trace, bank)


_contract: type[Metric] = Indicator


def offer(indicator: Indicator) -> Component[Settings, Metric]:
    """The component of an indicator that has nothing to choose."""
    return Component(indicator.name, Settings, lambda _: indicator)


def weeks(trace: StepRecord) -> Floats:
    """How long every scenario lasts, [N]."""
    return trace.flows.live.sum(0) * trace.flows.step_hours / HOURS_OF_A_WEEK


def lived(trace: StepRecord, values: Floats) -> Floats:
    """The same values, [T, N, ...], with zeros after the end of each scenario."""
    live = trace.flows.live
    return np.where(live.reshape(live.shape + (1,) * (values.ndim - live.ndim)), values, 0.0)


def weekly(trace: StepRecord, amounts: Floats) -> Floats:
    """What the rows of every home, [T, N, B], add up to: per home and week, [N]."""
    return lived(trace, amounts).sum(0).mean(-1) / weeks(trace)


def ratio(part: Floats, whole: Floats) -> Floats:
    """``part`` of ``whole``, and NaN where there is no whole."""
    return np.divide(part, whole, out=np.full(np.shape(whole), np.nan), where=whole > 0)
