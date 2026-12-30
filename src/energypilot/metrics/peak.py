"""The highest power that is bought. A maximum is a single row, so two gentler measures go with it."""

import numpy as np

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import Indicator, lived, offer


def _together_kw(trace: StepRecord) -> Floats:
    """What the whole community buys, [T, N]. What one home sells is used by another one."""
    return np.maximum(lived(trace, trace.flows.net_kw).sum(-1), 0.0)


def _home(trace: StepRecord, bank: ScenarioBank) -> Floats:
    return np.maximum(lived(trace, trace.flows.net_kw).max(0), 0.0).mean(-1)


def _community(trace: StepRecord, bank: ScenarioBank) -> Floats:
    return _together_kw(trace).max(0)


def _daily(trace: StepRecord, bank: ScenarioBank) -> Floats:
    f, kw = trace.flows, _together_kw(trace)
    weekday = bank.series.day_of_week[f.scenario, f.row]
    day = np.zeros(f.row.shape, np.int64)
    day[1:] = np.cumsum(weekday[1:] != weekday[:-1], axis=0)
    highest = np.zeros((day.max() + 1, day.shape[1]))
    copies: Ints = np.indices(day.shape)[1]
    np.maximum.at(highest, (day, copies), kw)
    return highest.sum(0) / (np.where(f.live, day, 0).max(0) + 1)


def _p99(trace: StepRecord, bank: ScenarioBank) -> Floats:
    percentile: Floats = np.nanpercentile(np.where(trace.flows.live, _together_kw(trace), np.nan), 99, axis=0)
    return percentile


COMPONENTS = (
    offer(Indicator("home_peak_kw", "kW", "lower", _home)),
    offer(Indicator("community_peak_kw", "kW", "lower", _community)),
    offer(Indicator("community_daily_peak_kw", "kW", "lower", _daily)),
    offer(Indicator("community_p99_kw", "kW", "lower", _p99)),
)
