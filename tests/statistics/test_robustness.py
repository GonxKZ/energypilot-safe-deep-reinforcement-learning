"""How much of what could be won is won, and what is left of it when things get worse."""

import numpy as np
import pytest

from energypilot.statistics.robustness import drop, position, robustness
from tests.statistics.tables import table


def test_the_position_is_zero_for_the_rule_and_one_for_the_plan() -> None:
    scores = table({"rule": [[100.0, 200.0]], "plan": [[80.0, 160.0]], "agent": [[90.0, 180.0], [110.0, 220.0]]})

    told = position(scores, rule="rule", plan="plan")

    assert told.columns == ["method", "seed", "position"]
    assert told.rows() == [("rule", 0, 0.0), ("plan", 0, 1.0), ("agent", 0, 0.5), ("agent", 1, -0.5)]


@pytest.mark.parametrize(("plan", "refuses"), [(95.1, True), (94.9, False), (100.0, True), (120.0, True)])
def test_the_position_refuses_to_divide_by_almost_nothing(plan: float, refuses: bool) -> None:
    scores = table({"rule": [[100.0] * 3], "plan": [[plan] * 3], "agent": [[97.0] * 3]})

    told = position(scores, rule="rule", plan="plan")["position"]

    assert told.is_nan().all() == refuses


def test_the_worst_fifth_and_the_scenarios_that_are_won() -> None:
    gains = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -5.0]
    scores = table({"rule": [[100.0] * 10], "agent": [[100 - gain for gain in gains], [99.0] * 10]})

    told = robustness(scores, reference="rule").filter(method="agent")

    assert told["gain"].to_list() == pytest.approx([0.4, 1.0])
    assert told["worst_fifth"].to_list() == [-4.0, 1.0]
    assert told["won"].to_list() == [0.5, 1.0]


def test_the_worst_fifth_has_at_least_one_scenario() -> None:
    scores = table({"rule": [[10.0] * 3], "agent": [[9.0, 8.0, 12.0]]})

    assert robustness(scores, reference="rule").filter(method="agent")["worst_fifth"].to_list() == [-2.0]


def test_the_drop_is_the_part_of_the_cost_of_the_rule_that_is_no_longer_saved() -> None:
    """Under the new tariff everything costs the double, so money alone would tell nothing."""
    usual = table({"rule": [[100.0] * 2], "agent": [[90.0] * 2, [80.0] * 2], "mpc": [[85.0] * 2]})
    changed = table({"rule": [[200.0] * 2], "agent": [[190.0] * 2, [210.0] * 2], "mpc": [[170.0] * 2]})

    told = drop(usual, changed, reference="rule")

    assert told.columns == ["method", "seed", "usual", "changed", "drop"]
    rows = {row[:2]: row[2:] for row in told.iter_rows()}
    assert rows["agent", 0] == pytest.approx((0.10, 0.05, 0.05))
    assert rows["agent", 1] == pytest.approx((0.20, -0.05, 0.25))
    assert rows["mpc", 0] == pytest.approx((0.15, 0.15, 0.0))
    assert rows["rule", 0] == (0.0, 0.0, 0.0)


def test_who_did_not_play_both_conditions_has_no_drop() -> None:
    usual = table({"rule": [[100.0]], "agent": [[90.0]], "mpc": [[90.0]]})
    changed = table({"rule": [[100.0]], "agent": [[95.0]]})

    assert drop(usual, changed, reference="rule")["method"].unique(maintain_order=True).to_list() == ["rule", "agent"]


def test_nothing_is_said_of_a_rule_that_pays_nothing() -> None:
    free = table({"rule": [[0.0]], "agent": [[1.0]]})

    assert np.isnan(drop(free, free, reference="rule")["drop"].to_numpy()).all()
