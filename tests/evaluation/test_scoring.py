"""From a trace to rows: which value belongs to whom."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from energypilot.contracts.outcomes import Metric
from energypilot.evaluation.scoring import score
from energypilot.registry import discover
from energypilot.simulation.episode import run_episodes
from tests.contracts.check_outcomes import uneven
from tests.contracts.pieces import boxes, community, rule, simulate


def test_every_copy_has_a_row_for_every_indicator_with_its_labels() -> None:
    bank = community(scenarios=3)
    chosen = [2, 0, 2, 0]
    trace = run_episodes(simulate(bank, copies=4), rule("self-consumption"), boxes(), scenarios=np.array(chosen))

    scores = score(trace, bank, method="mine", seeds=np.array([7, 7, 8, 8]))

    assert scores.columns == ["method", "seed", "scenario", "community", "block", "metric", "value"]
    metrics = scores["metric"].unique(maintain_order=True).to_list()
    assert metrics == [name for name in discover("energypilot.metrics") if name not in {"decision_ms", "decision_ms_p95"}]
    assert scores.height == 4 * len(metrics)
    cost = scores.filter(metric="cost")
    assert cost["method"].unique().to_list() == ["mine"]
    assert cost["seed"].to_list() == [7, 7, 8, 8]
    assert cost["scenario"].to_list() == [bank.ids[g] for g in chosen]
    assert cost["community"].to_list() == ["+".join(bank.homes[g]) for g in chosen]
    assert cost["block"].to_list() == [bank.blocks[g] for g in chosen]


def test_the_values_are_those_of_the_indicators() -> None:
    bank = community(scenarios=3)
    trace = run_episodes(simulate(bank), rule("self-consumption"), boxes())

    scores = score(trace, bank, method="mine", seeds=np.zeros(3, np.int64))

    for name in ("cost", "battery_life", "community_p99_kw"):
        metric: Metric = discover("energypilot.metrics")[name].make({})
        assert scores.filter(metric=name)["value"].to_list() == pytest.approx(metric(trace, bank).tolist())
    assert scores["value"].dtype == pl.Float64


def test_who_else_was_in_the_group_does_not_change_a_digit() -> None:
    """NumPy adds a column in another order when it is alone, and a scenario that ends before waits for the others."""
    bank = uneven()

    def scored(*scenarios: int) -> pl.DataFrame:
        chosen = np.array(scenarios)
        trace = run_episodes(simulate(bank, copies=chosen.size), rule("self-consumption"), boxes(), scenarios=chosen)
        return score(trace, bank, method="mine", seeds=np.zeros(chosen.size, np.int64))

    together = scored(0, 1, 2, 3)

    for g, scenario in enumerate(bank.ids):
        assert_frame_equal(together.filter(scenario=scenario), scored(g), check_exact=True)
