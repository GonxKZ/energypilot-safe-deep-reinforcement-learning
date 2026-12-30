"""Every method against a reference on the same scenarios: how much better it is, how sure that is, and the verdict.

A gain is always positive when it is good: money saved, or a higher share. It is taken scenario by scenario, so that a
cold week, which costs more to everybody, is not an uncertainty.
"""

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Literal

import numpy as np
import polars as pl

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.statistics.intervals import drawn_interval, failure_interval, holm, iqm, iqm_interval, t_interval

type Better = Literal["lower", "higher"]
type Unit = Literal["block", "community"]
type Verdict = Literal["wins", "ties", "loses", "unknown"]

SHARE_THAT_MATTERS = 0.02  # of what the reference pays
SEEDS_FOR_IQM = 10
UNITS_TO_TRUST = 8


def verdict(gain: float, low: float, high: float, margin: float) -> Verdict:
    """What an interval of the gain allows to say. Without an interval, nothing."""
    if low > 0 and gain > margin:
        return "wins"
    if high < 0 and gain < -margin:
        return "loses"
    return "ties" if -margin <= low and high <= margin else "unknown"


def mean_of(scores: pl.DataFrame, method: str) -> float:
    """Mean of one metric for a method, over its seeds and scenarios."""
    values = scores.filter(method=method)["value"]
    if values.is_empty():
        there = ", ".join(sorted(scores["method"].unique()))
        raise ValueError(f"nobody is called {method!r}; there are {there}")
    return float(values.to_numpy().mean())


def margin_of(costs: pl.DataFrame, reference: str) -> float:
    """The least difference that matters: 2 % of what the reference pays."""
    return SHARE_THAT_MATTERS * abs(mean_of(costs, reference))


def compliance(scores: pl.DataFrame, *, service_kwh: float) -> pl.DataFrame:
    """Whether each seed keeps the weekly budget of service, on average, and leaves no excess that could be avoided.

    What it asked for above the limits, ``request_kwh``, does not count: that energy never reached the grid.
    """
    means = scores.filter(pl.col("metric").is_in(["service_kwh", "excess_kwh"])).pivot(
        "metric", index=["method", "seed"], values="value", aggregate_function="mean", maintain_order=True
    )
    # What is computed as a difference can end a hair above a budget that it meets.
    keeps = (pl.col("service_kwh") <= service_kwh + 1e-9) & (pl.col("excess_kwh") <= 0)
    return means.select("method", "seed", keeps.alias("complies"))


def compare(
    scores: pl.DataFrame,
    *,
    reference: str,
    margin: float,
    unit: Unit = "block",
    better: Better = "lower",
    complies: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Rows of one metric to one row per method, the best ones first and those that do not comply at the end.

    ``unit`` is what is drawn again besides the seeds: stretches of time or, when the claim is about new homes or there
    is a single stretch, communities. Of the two intervals, the wider one is ``low`` and ``high`` and decides the
    verdict. ``complies`` comes from ``compliance``; without it, everybody does.
    """
    players, where = _players(scores, reference, complies)
    unit = unit if where[unit].n_unique() > 1 else "community"
    units = where[unit].rank("dense").to_numpy().astype(np.int64)
    sign = 1.0 if better == "higher" else -1.0
    rows = [_told(player, players[reference], units, sign, margin) | {"unit": unit} for player in players.values()]
    return pl.DataFrame(rows).sort("complies", "gain", descending=True, maintain_order=True)


def pairs(scores: pl.DataFrame) -> pl.DataFrame:
    """Every two methods with seeds, by the test of Welch: rows of one metric to the difference between their means.

    ``p_holm`` is the p-value corrected for having looked at all the pairs.
    """
    from scipy import stats

    players, _ = _players(scores, scores["method"][0], None)
    means = {player.name: player.values.mean(1) for player in players.values() if len(player.values) > 1}
    both = list(combinations(means, 2))
    p_values = [float(stats.ttest_ind(means[one], means[other], equal_var=False).pvalue) for one, other in both]
    return pl.DataFrame(
        {
            "method": [one for one, _ in both],
            "other": [other for _, other in both],
            "difference": [float(means[one].mean() - means[other].mean()) for one, other in both],
            "p": p_values,
            "p_holm": holm(p_values),
        },
        schema={"method": pl.String, "other": pl.String, "difference": pl.Float64, "p": pl.Float64, "p_holm": pl.Float64},
    )


@dataclass(frozen=True, slots=True, eq=False)
class _Player:
    name: str
    values: Floats  # [seeds, scenarios]
    keeps: Bools  # [seeds] whether each one complies


def _players(scores: pl.DataFrame, reference: str, complies: pl.DataFrame | None) -> tuple[dict[str, _Player], pl.DataFrame]:
    """The values of every method, all with the same scenarios in the same order, and where each scenario comes from."""
    if scores["metric"].n_unique() > 1:
        raise ValueError("one metric at a time: filter the scores before")
    mean_of(scores, reference)  # it has to be there
    known = scores.filter(pl.col("value").is_not_nan())  # where a metric does not apply there is nothing to compare
    where = known.filter(method=reference).unique("scenario", keep="first", maintain_order=True)
    kept = {(method, seed): keeps for method, seed, keeps in complies.iter_rows()} if complies is not None else {}
    players: dict[str, _Player] = {}
    for name in scores["method"].unique(maintain_order=True):
        wide = known.filter(method=name).pivot("seed", index="scenario", values="value", maintain_order=True)
        values = where.select("scenario").join(wide, on="scenario", how="left", maintain_order="left").drop("scenario")
        if wide.height != where.height or values.null_count().sum_horizontal().item():
            raise ValueError(f"{name!r} and {reference!r} did not play the same scenarios")
        keeps = [kept.get((name, int(seed)), complies is None) for seed in values.columns]
        players[name] = _Player(name, values.to_numpy().T.astype(np.float64), np.array(keeps, np.bool_))
    return players, where


def _told(player: _Player, rule: _Player, units: Ints, sign: float, margin: float) -> dict[str, Any]:
    ours, theirs = sign * player.values, sign * rule.values
    gains = ours - theirs.mean(0)
    gain, of_seeds, seeds = float(gains.mean()), gains.mean(1), len(gains)
    by_seed, by_unit = t_interval(ours.mean(1), theirs.mean(1)), drawn_interval(ours, theirs, units)
    # With a single unit the second interval does not exist, and the first one alone would be too optimistic.
    low, high = by_seed if by_seed[1] - by_seed[0] > by_unit[1] - by_unit[0] else by_unit
    nothing = (np.nan, np.nan)
    middle, of_middle = (iqm(gains), iqm_interval(gains)) if seeds >= SEEDS_FOR_IQM else (np.nan, nothing)
    lost = int((~player.keeps | ((of_seeds < 0) & (player is not rule))).sum())
    of_failures = failure_interval(lost, seeds)
    complies, rule_complies = bool(player.keeps.all()), bool(rule.keeps.all())
    if player is rule:
        ruled = "reference"
    elif complies != rule_complies:  # who does not comply goes behind who does, whatever it costs
        ruled = "wins" if complies else "loses"
    else:
        ruled = verdict(gain, low, high, margin)
    return {
        "method": player.name,
        "value": float(player.values.mean()),
        "seeds": seeds,
        "scenarios": gains.shape[1],
        "gain": gain,
        "sd": float(of_seeds.std(ddof=1)) if seeds > 1 else np.nan,
        "t_low": by_seed[0],
        "t_high": by_seed[1],
        "drawn_low": by_unit[0],
        "drawn_high": by_unit[1],
        "low": low,
        "high": high,
        "iqm": middle,
        "iqm_low": of_middle[0],
        "iqm_high": of_middle[1],
        "worst": float(of_seeds.min()),
        "failures": lost,
        "failures_low": of_failures[0],
        "failures_high": of_failures[1],
        "complying": int(player.keeps.sum()),
        "complies": complies,
        "units": int(units.max()),
        "indicative": int(units.max()) < UNITS_TO_TRUST,
        "verdict": ruled,
    }
