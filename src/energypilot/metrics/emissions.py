"""CO2 of the energy that is bought, with the mean intensity of each hour: what is attributed, not what is avoided."""

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import Indicator, offer, weekly


def _co2(trace: StepRecord, bank: ScenarioBank) -> Floats:
    f = trace.flows
    return weekly(trace, f.step_hours * f.co2_kg[..., None] * np.maximum(f.net_kw, 0.0))


COMPONENTS = (offer(Indicator("co2_kg", "kg of CO2 per home and week", "lower", _co2)),)
