"""Every indicator that the project promises exists, and says its unit and its sense."""

import numpy as np
import pytest

from energypilot.contracts.outcomes import Metric
from energypilot.registry import discover
from tests.contracts.banks import still_bank, with_series
from tests.outcomes.days import play

EXCESSES = [
    f"{who}_excess_{when}_{what}"
    for who in ("home", "community")
    for when in ("before", "after")
    for what in ("rows", "kwh", "max_kw", "weeks")
]
PROMISED = {
    "lower": [
        *("cost", "energy_cost", "peak_cost", "wear_cost"),
        *("home_peak_kw", "community_peak_kw", "community_daily_peak_kw", "community_p99_kw"),
        *("co2_kg", "battery_cycles", "battery_life", "battery_life_cost"),
        *("service_kwh", "impossible_kwh", "request_kwh", "excess_kwh", *EXCESSES),
        *("filter_share", "fallback_share", "filter_distance_kw", "decision_ms", "decision_ms_p95"),
    ],
    "higher": ["return", "self_consumption", "self_sufficiency", "departures_met", "served"],
}


def promised() -> dict[str, Metric]:
    there = discover("energypilot.metrics")
    return {name: there[name].make({}) for names in PROMISED.values() for name in names}


def test_every_one_says_its_name_its_unit_and_its_sense() -> None:
    for name, metric in promised().items():
        assert metric.name == name
        assert metric.unit
        assert name in PROMISED[metric.better]


@pytest.mark.parametrize("rows", [1, 30])
def test_only_what_does_not_apply_is_not_a_number(rows: int) -> None:
    """A home with demand and a battery, but without sun, cars or limits."""
    bank = with_series(still_bank(rows=rows), load_kw=1.0)
    trace = play(bank, [(1.0, 0.0)] * rows)

    missing = {name for name, metric in promised().items() if np.isnan(metric(trace, bank)).any()}

    assert missing == {"self_consumption", "departures_met"}
