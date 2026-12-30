"""How much of what could be won a method wins, and what is left of it in the bad scenarios and in other conditions."""

import numpy as np
import polars as pl

from energypilot.statistics.compare import mean_of

LEAST_ROOM = 0.05  # of what the rule pays. With less, a position would divide by almost nothing


def position(costs: pl.DataFrame, *, rule: str, plan: str) -> pl.DataFrame:
    """Where each seed is between the rule, 0, and the plan that knew the future, 1. Below 0 it is worse than the rule.

    If the plan does not save at least 5 % there is no room to measure, and it is NaN: then only money tells something.
    """
    paid, best = mean_of(costs, rule), mean_of(costs, plan)
    room = paid - best if paid - best >= LEAST_ROOM * abs(paid) and paid > best else np.nan
    return _means(costs).select("method", "seed", position=(paid - pl.col("value")) / room)


def robustness(costs: pl.DataFrame, *, reference: str) -> pl.DataFrame:
    """For every seed, what it saves on average and in the fifth of the scenarios where it saves least, and how many it wins."""
    paid = costs.filter(method=reference).group_by("scenario").agg(pl.col("value").mean().alias("paid"))
    gains = costs.join(paid, on="scenario", maintain_order="left").with_columns(gain=pl.col("paid") - pl.col("value"))
    few = -(-paid.height // 5)  # rounded up
    return gains.group_by("method", "seed", maintain_order=True).agg(
        gain=pl.col("gain").mean(), worst_fifth=pl.col("gain").bottom_k(few).mean(), won=(pl.col("gain") > 0).mean()
    )


def drop(usual: pl.DataFrame, changed: pl.DataFrame, *, reference: str) -> pl.DataFrame:
    """What each seed stops saving when the conditions change, in shares of what the reference pays in each of them."""

    def saved(costs: pl.DataFrame, name: str) -> pl.DataFrame:
        paid = mean_of(costs, reference)
        share = (paid - pl.col("value")) / (abs(paid) or np.nan)
        return _means(costs).select("method", "seed", share.alias(name))

    both = saved(usual, "usual").join(saved(changed, "changed"), on=["method", "seed"], maintain_order="left")
    return both.with_columns(drop=pl.col("usual") - pl.col("changed"))


def _means(costs: pl.DataFrame) -> pl.DataFrame:
    return costs.group_by("method", "seed", maintain_order=True).agg(pl.col("value").mean())
