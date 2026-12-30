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


def every_metric() -> dict[str, Metric]:
    return {name: component.make({}) for name, component in discover("energypilot.metrics").items()}


def test_the_indicators_are_the_promised_ones() -> None:
    senses = {name: metric.better for name, metric in every_metric().items()}

    assert senses == {name: sense for sense, names in PROMISED.items() for name in names}


def test_every_one_says_its_name_and_its_unit() -> None:
    for name, metric in every_metric().items():
        assert metric.name == name
        assert metric.unit


@pytest.mark.parametrize("rows", [1, 30])
def test_only_what_does_not_apply_is_not_a_number(rows: int) -> None:
    """A home with demand and a battery, but without sun, cars or limits."""
    bank = with_series(still_bank(rows=rows), load_kw=1.0)
    trace = play(bank, [(1.0, 0.0)] * rows)

    missing = {name for name, metric in every_metric().items() if np.isnan(metric(trace, bank)).any()}

    assert missing == {"self_consumption", "departures_met"}
