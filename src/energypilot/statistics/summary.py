"""The two tables that a run leaves for people: every indicator of each scenario, and one row for each method."""

from collections.abc import Collection

import polars as pl

from energypilot.statistics.compare import Unit, compare, compliance, margin_of
from energypilot.statistics.robustness import position, robustness

LABELS = ("method", "seed", "scenario", "community", "block")


def indicators(scores: pl.DataFrame) -> pl.DataFrame:
    """A row for each method, seed and scenario, and a column for each indicator."""
    return scores.pivot("metric", index=LABELS, values="value", maintain_order=True)


def summary(
    scores: pl.DataFrame,
    *,
    reference: str,
    service_kwh: float,
    plan: str | None = None,
    bounds: Collection[str] = (),
    unit: Unit = "block",
) -> pl.DataFrame:
    """Who complies and for how much, in the order of ``compare``, with the mean of every indicator where it applies.

    ``service_kwh`` is the weekly budget. ``position`` needs the name of the best known plan, and is NaN without it.
    ``bounds`` are the methods that have seen the future: they are compared, but they are nobody's rivals.
    """
    costs = scores.filter(metric="cost")
    judged = compare(
        costs,
        reference=reference,
        margin=margin_of(costs, reference),
        unit=unit,
        complies=compliance(scores, service_kwh=service_kwh),
    )
    in_bad_times = robustness(costs, reference=reference).group_by("method").agg(pl.col("worst_fifth", "won").mean())
    known = scores.with_columns(pl.col("value").fill_nan(None))
    means = known.pivot("metric", index="method", values="value", aggregate_function="mean", maintain_order=True)
    told = judged.drop("value").with_columns(bound=pl.col("method").is_in(list(bounds)))
    told = told.join(in_bad_times, on="method", maintain_order="left")
    if plan is None:
        told = told.with_columns(position=pl.lit(float("nan")))
    else:
        places = position(costs, rule=reference, plan=plan).group_by("method").agg(pl.col("position").mean())
        told = told.join(places, on="method", maintain_order="left")
    return told.join(means.fill_null(float("nan")), on="method", maintain_order="left")
