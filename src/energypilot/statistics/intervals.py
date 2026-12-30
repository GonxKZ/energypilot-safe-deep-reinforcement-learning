"""Intervals of 95 % for a few seeds that play the same scenarios.

SciPy is loaded inside the functions because it takes a while, and a command that only prints a table does not need it.
"""

from collections.abc import Sequence
from math import sqrt

import numpy as np

from energypilot.contracts.arrays import Floats, Ints

TAILS = (0.025, 0.975)
RESAMPLES = 10_000
AT_ONCE = 500  # draws of the interquartile mean kept in memory


def t_interval(ours: Floats, theirs: Floats) -> tuple[float, float]:
    """Of the difference between two means of independent seeds, without supposing the same variance: that of Welch.

    A control that nobody trains has a single value and adds no variance. Against it, this is the usual t of Student. If
    neither of them was trained there are no seeds to count, and it is NaN.
    """
    from scipy import stats

    spread = [(values.var(ddof=1) / values.size, values.size - 1) for values in (ours, theirs) if values.size > 1]
    if not spread:
        return np.nan, np.nan
    centre, variance = float(ours.mean() - theirs.mean()), float(sum(one for one, _ in spread))
    if variance == 0.0:
        return centre, centre
    freedom = variance**2 / sum(one**2 / free for one, free in spread)
    half = float(stats.t.ppf(TAILS[1], freedom)) * sqrt(variance)
    return centre - half, centre + half


def drawn_interval(ours: Floats, theirs: Floats, units: Ints, *, resamples: int = RESAMPLES) -> tuple[float, float]:
    """Of the same difference, drawing again at once the seeds and the ``units`` of the scenarios, that go whole.

    ``ours`` and ``theirs`` have a row for each seed and a column for each scenario. With one unit it is NaN.
    """
    labels, unit = np.unique(units, return_inverse=True)
    if labels.size < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(0)  # the same draws every time, so that a table can be repeated
    member = np.eye(labels.size)[unit]  # [J, K]
    drawn = _draws(rng, labels.size, resamples)
    size = drawn @ member.sum(0)
    means = [((_draws(rng, len(side), resamples) @ (side @ member)) * drawn).sum(1) / len(side) / size for side in (ours, theirs)]
    low, high = np.quantile(means[0] - means[1], TAILS)
    return float(low), float(high)


def _draws(rng: np.random.Generator, things: int, resamples: int) -> Floats:
    """How many times each thing comes out when as many as there are get drawn with replacement, [resamples, things]."""
    return rng.multinomial(things, np.full(things, 1 / things), size=resamples).astype(np.float64)


def iqm(gains: Floats) -> float:
    """Interquartile mean: that of the half of the values in the middle."""
    from scipy import stats

    return float(stats.trim_mean(gains, 0.25, axis=None))


def iqm_interval(gains: Floats) -> tuple[float, float]:
    """Drawing seeds and, inside each one, scenarios. ``gains`` has a row for each seed."""
    from scipy import stats

    rng = np.random.default_rng(0)
    seeds, scenarios = gains.shape
    means: list[Floats] = []
    for _ in range(RESAMPLES // AT_ONCE):
        rows = rng.integers(0, seeds, (AT_ONCE, seeds, 1))
        columns = rng.integers(0, scenarios, (AT_ONCE, seeds, scenarios))
        means.append(np.asarray(stats.trim_mean(gains[rows, columns].reshape(AT_ONCE, -1), 0.25, axis=1)))
    low, high = np.quantile(np.concatenate(means), TAILS)
    return float(low), float(high)


def failure_interval(failures: int, seeds: int) -> tuple[float, float]:
    """Exact interval, that of Clopper and Pearson, of the share of trainings that fail."""
    from scipy import stats

    low, high = stats.binomtest(failures, seeds).proportion_ci(TAILS[1] - TAILS[0], method="exact")
    return float(low), float(high)


def holm(p_values: Sequence[float]) -> list[float]:
    """The p-values corrected for looking at all of them, by the method of Holm."""
    corrected, least = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(sorted(range(len(p_values)), key=lambda i: p_values[i])):
        least = max(least, min((len(p_values) - rank) * p_values[i], 1.0))
        corrected[i] = least
    return corrected
