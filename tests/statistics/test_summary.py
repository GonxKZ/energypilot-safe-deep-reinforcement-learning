"""The main table: what each method costs, whether it complies and the mean of everything else."""

import math

import numpy as np
import polars as pl
import pytest

from energypilot.statistics.summary import indicators, summary
from tests.statistics.tables import table

COSTS = {"rule": [[10.0, 12.0, 14.0]], "mine": [[8.0, 9.0, 13.0]], "plan": [[5.0, 6.0, 7.0]]}


def scores(**others: dict[str, list[list[float]]]) -> pl.DataFrame:
    """Rows of the cost, of the two things that nobody may do and of whatever else is asked for."""
    nothing = {name: [[0.0] * 3] for name in COSTS}
    given = {"cost": COSTS, "service_kwh": nothing, "excess_kwh": nothing} | others
    return pl.concat([table(values, metric=metric) for metric, values in given.items()])


def row(told: pl.DataFrame, method: str) -> dict[str, float]:
    return told.row(by_predicate=pl.col("method") == method, named=True)


def test_the_cost_is_compared_and_the_other_indicators_are_means() -> None:
    told = summary(
        scores(self_consumption={"rule": [[0.5] * 3], "mine": [[0.6, 0.7, 0.8]], "plan": [[1.0] * 3]}),
        reference="rule",
        service_kwh=0.0,
    )

    assert told["method"].to_list() == ["plan", "mine", "rule"]
    mine = row(told, "mine")
    assert mine["cost"] == pytest.approx(10.0)
    assert mine["gain"] == pytest.approx(2.0)
    assert mine["self_consumption"] == pytest.approx(0.7)
    assert mine["won"] == 1.0
    assert mine["worst_fifth"] == pytest.approx(1.0)  # the one of three scenarios where it saves least
    assert row(told, "rule")["verdict"] == "reference"


def test_with_a_plan_it_says_how_much_of_what_could_be_won_is_won() -> None:
    told = summary(scores(), reference="rule", service_kwh=0.0, plan="plan")

    assert {name: row(told, name)["position"] for name in COSTS} == {"rule": 0.0, "mine": pytest.approx(1 / 3), "plan": 1.0}
    assert math.isnan(row(summary(scores(), reference="rule", service_kwh=0.0), "mine")["position"])


def test_who_has_seen_the_future_is_marked() -> None:
    told = summary(scores(), reference="rule", service_kwh=0.0, bounds={"plan"})

    assert dict(told.select("method", "bound").iter_rows()) == {"plan": True, "mine": False, "rule": False}


def test_who_misses_more_than_the_budget_goes_last_whatever_it_costs() -> None:
    missed = {"rule": [[0.0] * 3], "mine": [[0.2] * 3], "plan": [[0.6, 0.6, 0.6]]}

    told = summary(scores(service_kwh=missed), reference="rule", service_kwh=0.5)

    assert told["method"].to_list() == ["mine", "rule", "plan"]
    assert row(told, "plan")["verdict"] == "loses"


def test_what_does_not_apply_in_a_scenario_does_not_count_in_the_mean() -> None:
    without = {"rule": [[math.nan] * 3], "mine": [[math.nan, 0.4, 0.6]], "plan": [[1.0] * 3]}

    told = summary(scores(departures_met=without), reference="rule", service_kwh=0.0)

    assert row(told, "mine")["departures_met"] == pytest.approx(0.5)
    assert math.isnan(row(told, "rule")["departures_met"])


def test_the_indicators_of_a_scenario_go_in_one_row() -> None:
    wide = indicators(scores())

    assert wide.columns == ["method", "seed", "scenario", "community", "block", "cost", "service_kwh", "excess_kwh"]
    assert wide.height == 9
    np.testing.assert_array_equal(wide.filter(method="mine")["cost"].to_numpy(), COSTS["mine"][0])
