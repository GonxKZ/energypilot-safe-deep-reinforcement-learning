"""How much a control leans on its safety layer."""

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import A_WATT, SHARE, Indicator, lived, offer


def _mean(trace: StepRecord, values: Floats) -> Floats:
    """Mean over the rows of each scenario, [T, N] to [N]."""
    return lived(trace, values).sum(0) / trace.flows.live.sum(0)


def _acts(trace: StepRecord, bank: ScenarioBank) -> Floats:
    return _mean(trace, (trace.ruling.distance_kw > A_WATT).astype(np.float64))


def _replaces(trace: StepRecord, bank: ScenarioBank) -> Floats:
    return _mean(trace, trace.ruling.replaced.astype(np.float64))


def _distance(trace: StepRecord, bank: ScenarioBank) -> Floats:
    return _mean(trace, trace.ruling.distance_kw)


COMPONENTS = (
    offer(Indicator("filter_share", SHARE, "lower", _acts)),
    offer(Indicator("fallback_share", SHARE, "lower", _replaces)),
    offer(Indicator("filter_distance_kw", "kW", "lower", _distance)),
)
