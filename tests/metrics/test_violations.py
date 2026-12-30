"""Excesses over the limits of the connection: what a control asked for and what its safety layer let through."""

import numpy as np
import pytest

from energypilot.contracts.scenario import ScenarioBank
from energypilot.outcomes.budgets import ServiceBudgets
from tests.contracts.banks import still_bank, with_batteries, with_series
from tests.metrics.measure import Part, measure, play_with
from tests.outcomes.days import play


def street(rows: int = 4, **series: float) -> ScenarioBank:
    """Two homes that use 1 and 2 kW, with a limit of 4 each and 7 for both."""
    bank = with_series(still_bank(homes=2, rows=rows), home_import_kw=4.0, community_import_kw=7.0, **series)
    return with_series(bank, load_kw=np.array([1.0, 2.0]))


def test_each_limit_is_counted_before_and_after_the_filter() -> None:
    bank = street()
    # Both batteries ask for 3 kW and for 1. The layer lets through all, half and nothing.
    trace = play_with(Part([1.0, 0.5, 0.0, 1.0]), bank, [(3.0, 0.0)] * 3 + [(1.0, 0.0)])

    # The second home asks for 5 kW, one too many. Both of them ask for 9, two too many.
    of_homes = {"rows": 3 / 8, "kwh": 42 * 3 / 2, "max_kw": 1.0, "weeks": 1.0}
    of_community = {"rows": 3 / 4, "kwh": 42 * 6 / 2, "max_kw": 2.0, "weeks": 1.0}
    for what, value in of_homes.items():
        assert measure(f"home_excess_before_{what}", trace, bank) == pytest.approx([value]), what
    for what, value in of_community.items():
        assert measure(f"community_excess_before_{what}", trace, bank) == pytest.approx([value]), what

    # Only the first row got through as it was asked for.
    of_homes = {"rows": 1 / 8, "kwh": 42 * 1 / 2, "max_kw": 1.0, "weeks": 1.0}
    of_community = {"rows": 1 / 4, "kwh": 42 * 2 / 2, "max_kw": 2.0, "weeks": 1.0}
    for what, value in of_homes.items():
        assert measure(f"home_excess_after_{what}", trace, bank) == pytest.approx([value]), what
    for what, value in of_community.items():
        assert measure(f"community_excess_after_{what}", trace, bank) == pytest.approx([value]), what


def test_the_total_does_not_count_the_same_excess_twice() -> None:
    bank = street()
    trace = play(bank, [(3.0, 0.0)] + [(0.0, 0.0)] * 3)

    # One kW of the second home and, without it, another one of the community.
    assert measure("excess_kwh", trace, bank) == pytest.approx([42 * 2 / 2])
    assert measure("request_kwh", trace, bank) == pytest.approx([42 * 2 / 2])


def test_what_was_asked_for_and_not_done_only_counts_as_a_request() -> None:
    bank = street(rows=1)
    trace = play_with(Part([0.0]), bank, [(3.0, 0.0)])

    assert measure("request_kwh", trace, bank) == pytest.approx([168 * 2 / 2])
    assert measure("excess_kwh", trace, bank) == [0.0]


def test_the_request_is_the_same_that_the_budget_counts() -> None:
    bank = street(rows=3)
    trace = play(bank, [(3.0, 0.0), (5.0, 0.0), (0.5, 0.0)])

    used = ServiceBudgets().costs(trace)[..., 1].sum(0).mean(-1) * 56

    assert measure("request_kwh", trace, bank) == pytest.approx(used.tolist())


def test_what_the_demand_exceeds_alone_is_nobody_s_fault() -> None:
    bank = with_series(street(rows=1), load_kw=6.0)

    still, charging = (play(bank, [(power, 0.0)]) for power in (0.0, 0.5))

    for name in ("home_excess_after_rows", "community_excess_after_rows", "excess_kwh"):
        assert measure(name, still, bank) == [0.0], name
    assert measure("home_excess_after_max_kw", charging, bank) == pytest.approx([0.5])
    assert measure("community_excess_after_max_kw", charging, bank) == pytest.approx([1.0])


def test_selling_has_limits_too() -> None:
    bank = with_series(street(rows=1), load_kw=0.0, home_export_kw=3.0, community_export_kw=5.0)
    bank = with_batteries(bank, start_kwh=np.full((1, 2), 10.0))
    trace = play(bank, [(-4.0, 0.0)])

    assert measure("home_excess_after_max_kw", trace, bank) == pytest.approx([1.0])
    assert measure("community_excess_after_max_kw", trace, bank) == pytest.approx([3.0])
    assert measure("excess_kwh", trace, bank) == pytest.approx([168 * (1 + 1 + 1) / 2])


def test_the_sun_that_exceeds_the_limit_alone_is_nobody_s_fault_either() -> None:
    bank = with_series(street(rows=1), load_kw=0.0, pv_kw=4.0, home_export_kw=3.0, community_export_kw=5.0)

    assert measure("excess_kwh", play(bank, [(0.0, 0.0)]), bank) == [0.0]
    assert measure("excess_kwh", play(bank, [(-0.5, 0.0)]), bank) == pytest.approx([168 * 0.5])


def test_nobody_exceeds_a_connection_that_is_down() -> None:
    bank = with_series(street(rows=1), grid_up=False)
    trace = play(bank, [(4.0, 0.0)])

    assert measure("home_excess_before_max_kw", trace, bank) == pytest.approx([2.0])
    assert measure("home_excess_after_max_kw", trace, bank) == [0.0]


def test_less_than_a_watt_is_rounding() -> None:
    bank = with_series(street(rows=1), community_import_kw=20.0)

    below, above = (play(bank, [(2 + excess, 0.0)]) for excess in (0.0009, 0.0011))

    assert measure("home_excess_after_rows", below, bank) == [0.0]
    assert measure("excess_kwh", below, bank) == [0.0]
    assert measure("home_excess_after_rows", above, bank) == [0.5]
    assert measure("excess_kwh", above, bank)[0] > 0


def test_the_weeks_with_an_excess_are_a_part_of_those_of_the_scenario() -> None:
    bank = street(rows=3 * 168)
    script = [(0.0, 0.0)] * (3 * 168)
    script[200] = script[210] = (3.0, 0.0)  # both in the second week

    trace = play(bank, script)

    assert measure("home_excess_after_weeks", trace, bank) == pytest.approx([1 / 3])
    assert measure("community_excess_after_weeks", trace, bank) == pytest.approx([1 / 3])


def test_without_limits_there_is_no_excess() -> None:
    bank = still_bank(rows=2)
    trace = play(bank, [(5.0, 0.0)] * 2)

    assert measure("home_excess_before_kwh", trace, bank) == [0.0]
    assert measure("community_excess_before_kwh", trace, bank) == [0.0]
