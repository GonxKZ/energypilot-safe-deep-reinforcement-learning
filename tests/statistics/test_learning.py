"""How soon an agent is better than the rule, once and for good."""

import polars as pl
import pytest

from energypilot.statistics.learning import sample_efficiency


def curves(**medians: list[float]) -> pl.DataFrame:
    """Three seeds for each method, one of them hopeless: the mean never beats a rule. There is a point every 1,000 steps."""
    return pl.DataFrame(
        {"method": method, "seed": seed, "step": 1000 * (i + 1), "value": value + spread}
        for method, values in medians.items()
        for seed, spread in enumerate((-3.0, 0.0, 50.0))
        for i, value in enumerate(values)
    )


def test_it_is_the_first_step_that_beats_the_rule_and_the_four_evaluations_after_it() -> None:
    told = sample_efficiency(curves(sac=[12, 9, 11, 9, 8, 7, 8, 9, 7]), rule=10.0, step_hours=1.0)

    assert told.rows(named=True) == [
        {
            "method": "sac",
            "steps": 4000,
            "years": pytest.approx(4000 / 8760),
            "all_steps": 4000,
            "all_years": pytest.approx(4000 / 8760),
        }
    ]


def test_the_steps_of_tuning_are_added_apart() -> None:
    told = sample_efficiency(curves(sac=[9] * 5), rule=10.0, step_hours=0.25, tuning_steps={"sac": 99_000})

    (row,) = told.rows(named=True)
    assert (row["steps"], row["all_steps"]) == (1000, 100_000)
    assert row["all_years"] == pytest.approx(100_000 * 0.25 / 8760)


@pytest.mark.parametrize("values", [[9, 9, 9, 9], [11] * 9, [9, 9, 9, 9, 10, 9, 9, 9, 9]])
def test_who_never_stays_ahead_has_no_step(values: list[float]) -> None:
    told = sample_efficiency(curves(sac=values), rule=10.0, step_hours=1.0)

    assert told["steps"].to_list() == [None]
    assert told["all_years"].to_list() == [None]


def test_the_sense_of_the_metric_matters() -> None:
    told = sample_efficiency(
        curves(sac=[9, 11, 11, 11, 11, 11], ppo=[11, 9, 9, 9, 9, 9]), rule=10.0, step_hours=1.0, better="higher"
    )

    assert dict(told.select("method", "steps").iter_rows()) == {"sac": 2000, "ppo": None}
