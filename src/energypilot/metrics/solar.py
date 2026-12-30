"""What part of the sun is used at home, and what part of the demand the grid does not see. Every home has its meter."""

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import SHARE, Indicator, lived, offer, ratio


def _total(trace: StepRecord, values: Floats) -> Floats:
    return lived(trace, values).sum((0, 2))


def _self_consumption(trace: StepRecord, bank: ScenarioBank) -> Floats:
    f = trace.flows
    left_kw = np.maximum(f.pv_kw - f.load_kw - f.unit_kw.sum(-1), 0.0)  # sold or, during a power cut, lost
    return 1.0 - ratio(_total(trace, left_kw), _total(trace, f.pv_kw))


def _self_sufficiency(trace: StepRecord, bank: ScenarioBank) -> Floats:
    f = trace.flows
    used_kwh = f.step_hours * (f.load_kw + f.unit_kw[..., 1:].sum(-1)) - f.unserved_kwh
    return 1.0 - ratio(_total(trace, f.step_hours * np.maximum(f.net_kw, 0.0)), _total(trace, used_kwh))


COMPONENTS = (
    offer(Indicator("self_consumption", SHARE, "higher", _self_consumption)),
    offer(Indicator("self_sufficiency", SHARE, "higher", _self_sufficiency)),
)
