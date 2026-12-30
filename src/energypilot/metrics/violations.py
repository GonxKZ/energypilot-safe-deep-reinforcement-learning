"""Excesses over the limits of the connection, of each kind, before and after the safety layer.

Only what could be avoided counts: what the demand or the sun exceed alone is nobody's fault. Each limit is looked at by
itself, so the same kW can be an excess of its home and of the community. ``excess_kwh`` and ``request_kwh`` count it once.
"""

from typing import Literal

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.outcomes import Metric
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import (
    A_WATT,
    ENERGY,
    HOURS_OF_A_WEEK,
    SHARE,
    Indicator,
    Measure,
    lived,
    offer,
    weekly,
    weeks,
)
from energypilot.outcomes.budgets import ServiceBudgets
from energypilot.registry import Component, Settings

type Who = Literal["home", "community"]
type When = Literal["before", "after"]


def _over(power: Floats, alone: Floats, low: Floats, high: Floats) -> Floats:
    """How much ``power`` leaves the limits, and leaves them further than the demand alone. Positive when it buys too much."""
    bought = np.maximum(power - np.maximum(high, alone), 0.0)
    sold = np.maximum(np.minimum(low, alone) - power, 0.0)
    over = bought - sold
    return np.where(np.abs(over) > A_WATT, over, 0.0)


def _excess(trace: StepRecord, bank: ScenarioBank, who: Who, when: When) -> Floats:
    """Excess in kW, [T, N, B] for the homes and [T, N, 1] for the community."""
    f = trace.flows
    g, t = f.scenario, f.row
    alone = f.load_kw - f.pv_kw
    power = alone + trace.requested_kw.sum(-1) if when == "before" else f.net_kw
    if who == "home":
        over = _over(power, alone, -bank.series.home_export_kw[g, t], f.home_import_kw)
    else:
        limits = -bank.series.community_export_kw[g, t], f.community_import_kw
        over = _over(power.sum(-1), alone.sum(-1), *limits)[..., None]
    return lived(trace, np.abs(over))


def _rows(who: Who, when: When) -> Measure:
    def measure(trace: StepRecord, bank: ScenarioBank) -> Floats:
        over = _excess(trace, bank, who, when)
        return (over > 0).sum((0, 2)) / (trace.flows.live.sum(0) * over.shape[2])

    return measure


def _kwh(who: Who, when: When) -> Measure:
    def measure(trace: StepRecord, bank: ScenarioBank) -> Floats:
        whole = trace.flows.step_hours * _excess(trace, bank, who, when).sum((0, 2))
        return whole / trace.flows.net_kw.shape[2] / weeks(trace)

    return measure


def _most(who: Who, when: When) -> Measure:
    def measure(trace: StepRecord, bank: ScenarioBank) -> Floats:
        return _excess(trace, bank, who, when).max((0, 2))

    return measure


def _weeks(who: Who, when: When) -> Measure:
    def measure(trace: StepRecord, bank: ScenarioBank) -> Floats:
        """Weeks counted from the beginning of the scenario. The last one may be shorter."""
        any_over = (_excess(trace, bank, who, when) > 0).any(-1)
        rows = round(HOURS_OF_A_WEEK / trace.flows.step_hours)
        firsts = np.arange(0, any_over.shape[0], rows)
        with_any = np.logical_or.reduceat(any_over, firsts, axis=0).sum(0)
        return with_any / np.ceil(trace.flows.live.sum(0) / rows)

    return measure


def _once(trace: StepRecord, bank: ScenarioBank) -> Floats:
    """Avoidable excess that was carried out. The community only answers for what is not already an excess of a home."""
    f = trace.flows
    g, t = f.scenario, f.row
    alone = f.load_kw - f.pv_kw
    own = _over(f.net_kw, alone, -bank.series.home_export_kw[g, t], f.home_import_kw)
    limits = -bank.series.community_export_kw[g, t], f.community_import_kw
    shared = _over((f.net_kw - own).sum(-1), alone.sum(-1), *limits)
    return weekly(trace, f.step_hours * (np.abs(own) + np.abs(shared)[..., None] / alone.shape[-1]))


def _requested(trace: StepRecord, bank: ScenarioBank) -> Floats:
    return weekly(trace, ServiceBudgets().costs(trace)[..., 1])


def _kinds() -> tuple[Component[Settings, Metric], ...]:
    whos: tuple[Who, ...] = ("home", "community")
    whens: tuple[When, ...] = ("before", "after")
    ways = (("rows", SHARE, _rows), ("kwh", ENERGY, _kwh), ("max_kw", "kW", _most), ("weeks", SHARE, _weeks))
    return tuple(
        offer(Indicator(f"{who}_excess_{when}_{what}", unit, "lower", way(who, when)))
        for who in whos
        for when in whens
        for what, unit, way in ways
    )


COMPONENTS = (
    offer(Indicator("request_kwh", ENERGY, "lower", _requested)),
    offer(Indicator("excess_kwh", ENERGY, "lower", _once)),
    *_kinds(),
)
