"""How long a control thinks. It only means something in a trace of one community, played on one thread.

In a batch the time is shared out among the copies, and that favours a network over a control that solves a problem for
each one. ``evaluation.latency`` plays the trace that these two need.
"""

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import Indicator, Measure, offer


def _percentile(q: float) -> Measure:
    def measure(trace: StepRecord, bank: ScenarioBank) -> Floats:
        lasted: Floats = np.nanpercentile(np.where(trace.flows.live, trace.decision_ms, np.nan), q, axis=0)
        return lasted / trace.flows.net_kw.shape[2]

    return measure


COMPONENTS = (
    offer(Indicator("decision_ms", "ms per decision and home, median", "lower", _percentile(50))),
    offer(Indicator("decision_ms_p95", "ms per decision and home, 95th percentile", "lower", _percentile(95))),
)
