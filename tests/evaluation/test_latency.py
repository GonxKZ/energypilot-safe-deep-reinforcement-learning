"""How long a decision takes, always measured in the same way: one community, one thread and a process of its own."""

import os

import polars as pl

from energypilot.evaluation.latency import latency
from tests.contracts.pieces import community
from tests.evaluation.players import candidate


def test_only_controls_with_one_seed_are_timed_and_with_the_labels_of_the_scores() -> None:
    bank = community(scenarios=2, days=2)
    before = dict(os.environ)

    times = latency(bank, [candidate("idle"), candidate("replay", oracle=True), candidate("idle", method="two", seeds=(1, 2))])

    assert times.columns == ["method", "seed", "scenario", "community", "block", "metric", "value"]
    assert times.select("method", "scenario", "metric").rows() == [
        ("idle", bank.ids[0], "decision_ms"),
        ("idle", bank.ids[0], "decision_ms_p95"),
    ]
    middle, high = times["value"]
    assert 0 < middle <= high < 1000
    assert dict(os.environ) == before


def test_without_anybody_to_time_there_are_no_rows() -> None:
    times = latency(community(scenarios=1, days=1), [candidate("replay", oracle=True)])

    assert times.is_empty()
    assert times.schema["value"] == pl.Float64
