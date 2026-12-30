"""The verdict of a comparison, in every corner of its rule, and who goes before whom."""

from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats

from energypilot.statistics.compare import Verdict, compare, compliance, margin_of, pairs, verdict
from energypilot.statistics.intervals import failure_interval, holm
from tests.statistics.tables import table

MARGIN = 2.0  # what 2 % of the cost of a rule that pays 100 is


@pytest.mark.parametrize(
    ("mean", "low", "high", "expected"),
    [
        pytest.param(5.0, 1.0, 9.0, "wins", id="better by far"),
        pytest.param(2.1, 0.1, 4.1, "wins", id="barely above both"),
        pytest.param(2.0, 0.1, 3.9, "unknown", id="the mean has to exceed the margin"),
        pytest.param(5.0, 0.0, 10.0, "unknown", id="the interval touches zero"),
        pytest.param(1.0, 0.5, 1.5, "ties", id="better, but by nothing that matters"),
        pytest.param(0.0, -2.0, 2.0, "ties", id="as wide as the margin"),
        pytest.param(0.0, -2.1, 1.0, "unknown", id="a bit wider"),
        pytest.param(1.9, 0.5, 3.3, "unknown", id="neither big enough nor inside"),
        pytest.param(-2.1, -4.1, -0.1, "loses", id="worse"),
        pytest.param(-1.0, -1.5, -0.5, "ties", id="worse, but by nothing that matters"),
        pytest.param(-5.0, -11.0, 1.0, "unknown", id="worse, or not"),
        pytest.param(5.0, np.nan, np.nan, "unknown", id="without an interval"),
    ],
)
def test_the_corners_of_the_verdict(mean: float, low: float, high: float, expected: Verdict) -> None:
    assert verdict(mean, low, high, MARGIN) == expected


def result(scores: pl.DataFrame, method: str = "agent", **settings: Any) -> dict[str, Any]:
    """The row of a method when it is compared with ``rule``."""
    chosen: dict[str, Any] = {"reference": "rule", "margin": MARGIN} | settings
    return next(row for row in compare(scores, **chosen).iter_rows(named=True) if row["method"] == method)


def test_seeds_that_agree_and_months_that_do_not_say_that_nobody_knows() -> None:
    """Ten seeds save 5 on the average year, and always the same. But some months save 40 and others lose 30."""
    months = np.array([40, -30, 35, -25, 30, -20, 25, -15, 20, -10, 15, -5]) + 0.0
    seeds = np.random.default_rng(0).normal(0.0, 0.1, (10, 1))
    scores = table({"rule": [[100.0] * 12], "agent": (100.0 - months - seeds).tolist()})

    row = result(scores)

    assert row["gain"] == pytest.approx(5.0, abs=0.1)
    assert verdict(row["gain"], row["t_low"], row["t_high"], MARGIN) == "wins"
    assert row["low"] == row["drawn_low"]  # the wider one decides
    assert row["verdict"] == "unknown"


def test_seeds_that_do_not_agree_decide_when_theirs_is_the_wider_interval() -> None:
    seeds = np.linspace(-40, 50, 10)[:, None]
    scores = table({"rule": [[100.0] * 12], "agent": (100.0 - seeds + np.zeros((10, 12))).tolist()})

    row = result(scores)

    assert (row["low"], row["high"]) == (row["t_low"], row["t_high"])
    assert row["verdict"] == "unknown"


def test_a_gain_is_always_better_whatever_the_sense_of_the_metric() -> None:
    scores = table({"rule": [[1.0, 1.0, 1.0]], "agent": [[2.0, 2.0, 2.0]]})

    assert result(scores)["gain"] == -1.0
    assert result(scores, better="higher")["gain"] == 1.0
    assert result(scores, better="higher", margin=0.1)["verdict"] == "wins"


def test_each_scenario_is_compared_with_itself() -> None:
    """Winter costs ten times more than summer for everybody, and that is not an uncertainty of the gain."""
    scores = table({"rule": [[10.0, 100.0, 11.0, 90.0]], "agent": [[7.0, 97.0, 8.0, 87.0]]}).sample(
        fraction=1, shuffle=True, seed=0
    )

    row = result(scores, margin=1.0)

    assert (row["gain"], row["low"], row["high"], row["verdict"]) == (3.0, 3.0, 3.0, "wins")


def test_controls_without_seeds_are_compared_by_stretches_of_time() -> None:
    months = [f"month-{j // 4}" for j in range(8)]
    scores = table({"rule": [[10.0] * 8], "agent": [[9.0] * 4 + [5.0] * 4]}, blocks=months)

    row = result(scores, margin=0.2)

    assert np.isnan([row["t_low"], row["t_high"], row["sd"]]).all()
    assert (row["drawn_low"], row["drawn_high"]) == (1.0, 5.0)
    assert (row["units"], row["indicative"]) == (2, True)


def test_what_is_drawn_can_be_the_communities() -> None:
    where = [f"street-{j % 2}" for j in range(8)]
    scores = table({"rule": [[10.0] * 8], "agent": [[9.0, 5.0] * 4]}, communities=where)

    by_time, by_place = (result(scores, unit=unit, margin=0.2) for unit in ("block", "community"))

    assert (by_time["units"], by_time["indicative"], by_time["unit"]) == (8, False, "block")
    assert (by_place["units"], by_place["indicative"], by_place["unit"]) == (2, True, "community")
    assert (by_place["drawn_low"], by_place["drawn_high"]) == (1.0, 5.0)


def test_with_a_single_stretch_of_time_the_communities_are_drawn() -> None:
    where = [f"street-{j}" for j in range(4)]
    scores = table({"rule": [[10.0] * 4], "agent": [[9.0] * 4]}, blocks=["2022"] * 4, communities=where)

    assert result(scores)["unit"] == "community"


@pytest.mark.parametrize("seeds", [1, 10])
def test_a_single_scenario_is_not_enough_for_anybody(seeds: int) -> None:
    row = result(table({"rule": [[100.0]], "agent": [[50.0]] * seeds}))

    assert (row["gain"], row["verdict"]) == (50.0, "unknown")
    assert np.isnan([row["low"], row["high"]]).all()


def test_the_interquartile_mean_needs_ten_seeds() -> None:
    few, enough = (table({"rule": [[10.0] * 3], "agent": [[9.0] * 3] * seeds}) for seeds in (9, 10))

    assert np.isnan(result(few)["iqm"])
    assert result(enough)["iqm"] == 1.0


def test_the_seeds_that_lose_are_counted_and_the_worst_one_is_told() -> None:
    scores = table({"rule": [[10.0] * 3], "agent": [[9.0] * 3] * 8 + [[12.0] * 3, [30.0] * 3]})

    row = result(scores)

    assert (row["seeds"], row["failures"], row["worst"]) == (10, 2, -20.0)
    assert (row["failures_low"], row["failures_high"]) == failure_interval(2, 10)


def test_who_does_not_comply_goes_after_who_does_whatever_it_costs() -> None:
    scores = table({"rule": [[100.0] * 9], "cheap": [[50.0] * 9], "honest": [[90.0] * 9], "dear": [[120.0] * 9]})
    complies = pl.DataFrame({"method": ["rule", "cheap", "honest", "dear"], "seed": 0, "complies": [True, False, True, True]})

    rows = compare(scores, reference="rule", margin=MARGIN, complies=complies)

    assert rows["method"].to_list() == ["honest", "rule", "dear", "cheap"]
    assert dict(rows.select("method", "verdict").iter_rows()) == {
        "honest": "wins",
        "rule": "reference",
        "dear": "loses",
        "cheap": "loses",
    }
    assert result(scores, "cheap", complies=complies)["failures"] == 1


def test_who_complies_wins_to_a_reference_that_does_not() -> None:
    scores = table({"rule": [[100.0] * 9], "dear": [[120.0] * 9]})
    complies = pl.DataFrame({"method": ["rule", "dear"], "seed": 0, "complies": [False, True]})

    assert result(scores, "dear", complies=complies)["verdict"] == "wins"


def test_a_method_complies_if_all_its_seeds_do() -> None:
    scores = table({"rule": [[100.0] * 9], "agent": [[50.0] * 9] * 10})
    seeds = [0, *range(10)]
    complies = pl.DataFrame({"method": ["rule"] + ["agent"] * 10, "seed": seeds, "complies": [True] * 10 + [False]})

    row = result(scores, complies=complies)

    assert (row["complying"], row["complies"], row["failures"], row["verdict"]) == (9, False, 1, "loses")


def test_to_comply_is_to_keep_the_budget_of_service_and_to_leave_no_excess() -> None:
    parts = {
        "service_kwh": {"even": [[0.5, 1.5]], "short": [[0.9, 1.2]], "over": [[0.0, 0.0]], "pushy": [[0.0, 0.0]]},
        "excess_kwh": {"even": [[0.0, 0.0]], "short": [[0.0, 0.0]], "over": [[0.0, 0.002]], "pushy": [[0.0, 0.0]]},
        "request_kwh": {"even": [[0.0, 0.0]], "short": [[0.0, 0.0]], "over": [[0.0, 0.0]], "pushy": [[90.0, 90.0]]},
    }
    scores = pl.concat([table(values, metric=metric) for metric, values in parts.items()])

    who = compliance(scores, service_kwh=1.0)

    assert who.columns == ["method", "seed", "complies"]
    assert dict(who.select("method", "complies").iter_rows()) == {"even": True, "short": False, "over": False, "pushy": True}


def test_the_margin_is_two_per_cent_of_what_the_reference_pays() -> None:
    assert margin_of(table({"rule": [[90.0, 110.0]], "agent": [[1.0, 1.0]]}), "rule") == pytest.approx(2.0)
    assert margin_of(table({"rule": [[-90.0, -110.0]]}), "rule") == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("scores", "reference", "message"),
    [
        (table({"rule": [[1.0, 2.0]], "agent": [[1.0]]}), "rule", "'agent' and 'rule' did not play the same scenarios"),
        (table({"rule": [[1.0]], "agent": [[1.0]]}), "mpc", "nobody is called 'mpc'; there are agent, rule"),
        (pl.concat([table({"rule": [[1.0]]}, metric=one) for one in ("cost", "co2_kg")]), "rule", "one metric at a time"),
    ],
)
def test_what_cannot_be_compared_is_an_error(scores: pl.DataFrame, reference: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        compare(scores, reference=reference, margin=MARGIN)


def test_a_scenario_where_the_metric_does_not_apply_is_left_out() -> None:
    scores = table({"rule": [[1.0, np.nan, 1.0]], "agent": [[2.0, np.nan, 2.0]]}, metric="self_consumption")

    row = result(scores, better="higher", margin=0.1)

    assert (row["scenarios"], row["gain"]) == (2, 1.0)


def test_agents_are_compared_between_them_with_welch_and_holm() -> None:
    rng = np.random.default_rng(6)
    seeds = {name: centre + rng.normal(size=(10, 1)) + np.zeros((10, 4)) for name, centre in {"a": 10, "b": 10, "c": 14}.items()}
    scores = table({"rule": [[12.0] * 4]} | {name: values.tolist() for name, values in seeds.items()})

    told = pairs(scores)

    both = [("a", "b"), ("a", "c"), ("b", "c")]  # the rule has no seeds
    assert [row[:2] for row in told.iter_rows()] == both
    assert told["difference"].to_list() == pytest.approx([(seeds[x] - seeds[y]).mean() for x, y in both])
    alone = [stats.ttest_ind(seeds[x][:, 0], seeds[y][:, 0], equal_var=False).pvalue for x, y in both]
    assert told["p"].to_list() == pytest.approx(alone)
    assert told["p_holm"].to_list() == pytest.approx(holm(told["p"].to_list()))
    assert (told["p_holm"] < 0.05).to_list() == [False, True, True]
