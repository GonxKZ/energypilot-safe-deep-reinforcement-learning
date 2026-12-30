"""Intervals for ten trainings: against SciPy, by hand and, above all, counting how often they are right."""

from collections.abc import Iterable
from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from energypilot.contracts.arrays import Floats
from energypilot.statistics.intervals import drawn_interval, failure_interval, holm, iqm, iqm_interval, t_interval

ONE = np.zeros(1)  # a control that nobody trains
DECISION = Path(__file__).parents[2] / "docs" / "decisiones" / "0009-la-unidad-es-la-semilla.md"


def test_the_t_interval_is_that_of_scipy() -> None:
    gains = np.random.default_rng(0).normal(1.0, 2.0, 10)

    expected = stats.ttest_1samp(gains, 0.0).confidence_interval(0.95)

    assert t_interval(gains, ONE) == pytest.approx(tuple(expected))


def test_against_another_control_with_seeds_it_is_that_of_welch() -> None:
    rng = np.random.default_rng(1)
    ours, theirs = rng.normal(1.0, 2.0, 10), rng.normal(0.0, 0.5, 5)

    expected = stats.ttest_ind(ours, theirs, equal_var=False).confidence_interval(0.95)

    assert t_interval(ours, theirs) == pytest.approx(tuple(expected))


def test_it_does_not_matter_which_of_the_two_has_the_seeds() -> None:
    gains = np.array([1.0, 2.0, 4.0])

    low, high = t_interval(gains, ONE)

    assert t_interval(ONE, gains) == pytest.approx((-high, -low))


def test_a_t_interval_by_hand() -> None:
    # Mean 2, standard deviation 1 and, with two degrees of freedom, 4.302653 in the table of Student.
    half = 4.302653 / sqrt(3)

    assert t_interval(np.array([1.0, 2.0, 3.0]), ONE) == pytest.approx((2 - half, 2 + half), rel=1e-6)


def test_two_controls_without_seeds_have_no_t_interval() -> None:
    assert np.isnan(t_interval(np.array([3.0]), ONE)).all()


def test_equal_seeds_have_an_interval_without_width() -> None:
    assert t_interval(np.full(10, 3.0), ONE) == (3.0, 3.0)


def seeds_that_play_the_same(rng: np.random.Generator, *, seeds: int = 10, scenarios: int = 8) -> Floats:
    """Gains whose true mean is 1. What is particular of a seed weighs as much as what is particular of each scenario."""
    return 1.0 + sqrt(0.5) * rng.normal(size=(seeds, 1)) + sqrt(0.5) * rng.normal(size=(seeds, scenarios))


def hits(intervals: Iterable[tuple[float, float]]) -> float:
    """How many of them hold the true mean, 1."""
    return float(np.mean([low <= 1.0 <= high for low, high in intervals]))


def assert_the_decision_says(*shares: float) -> None:
    told = DECISION.read_text()
    assert [share for share in shares if f"{100 * share:.1f} %".replace(".", ",") not in told] == []


def test_the_t_interval_of_ten_seeds_is_right_95_times_out_of_100() -> None:
    rng = np.random.default_rng(2)

    assert 0.92 <= hits(t_interval(seeds_that_play_the_same(rng).mean(1), ONE) for _ in range(1000)) <= 0.98


def test_eighty_cells_of_ten_seeds_are_not_eighty_pieces_of_evidence() -> None:
    """Why the unit is the seed."""
    rng = np.random.default_rng(2)
    tables = [seeds_that_play_the_same(rng) for _ in range(1000)]

    by_seed = hits(t_interval(one.mean(1), ONE) for one in tables)
    by_cell = hits(t_interval(one.ravel(), ONE) for one in tables)

    assert by_seed > 0.92
    assert by_cell < 0.7
    assert_the_decision_says(by_seed, by_cell)


def test_with_bad_months_only_the_interval_that_draws_them_is_right() -> None:
    """All the seeds play the same twelve months, so the seeds alone say nothing about another year."""
    rng = np.random.default_rng(3)
    months, rule = np.arange(12), np.zeros((1, 12))
    tables = [1.0 + 0.1 * rng.normal(size=(10, 1)) + rng.normal(size=12) + 0.1 * rng.normal(size=(10, 12)) for _ in range(300)]

    by_seed = hits(t_interval(one.mean(1), ONE) for one in tables)
    by_month = hits(drawn_interval(one, rule, months, resamples=1000) for one in tables)

    assert by_month > 0.85
    assert by_seed < 0.4
    assert_the_decision_says(by_seed, by_month)


def test_the_drawn_interval_of_two_months_by_hand() -> None:
    """Of the four equally likely draws, one repeats the first month and another one the second."""
    low, high = drawn_interval(np.array([[0.0, 4.0]]), np.zeros((1, 2)), np.array([0, 1]))

    assert (low, high) == (0.0, 4.0)


def test_a_month_is_drawn_whole() -> None:
    """Four weeks of a good month and four of a bad one are two pieces of evidence and not eight."""
    gains = np.array([[0.0] * 4 + [4.0] * 4])
    nothing = np.zeros((1, 8))

    by_month = drawn_interval(gains, nothing, np.repeat([0, 1], 4))
    by_week = drawn_interval(gains, nothing, np.arange(8))

    assert by_month == (0.0, 4.0)
    assert 0.0 < by_week[0] < by_week[1] < 4.0


def test_one_month_does_not_say_what_happens_in_the_others() -> None:
    assert np.isnan(drawn_interval(np.ones((10, 3)), np.zeros((1, 3)), np.zeros(3, np.int64))).all()


def test_the_seeds_of_the_reference_are_drawn_too() -> None:
    months, steady = np.arange(3), np.ones((1, 3))
    theirs = np.array([[0.0] * 3, [1.0] * 3])

    assert drawn_interval(steady, theirs[:1], months) == (1.0, 1.0)
    assert drawn_interval(steady, theirs, months) == (0.0, 1.0)


def test_the_interquartile_mean_is_the_trimmed_mean_of_scipy() -> None:
    values = np.random.default_rng(4).normal(size=(10, 7))

    assert iqm(values) == pytest.approx(stats.trim_mean(values.ravel(), 0.25))
    assert iqm(np.array([[-100.0, 1.0, 2.0, 100.0]])) == 1.5


def test_the_interval_of_the_interquartile_mean_holds_it_and_does_not_see_a_failure() -> None:
    gains = seeds_that_play_the_same(np.random.default_rng(5))
    broken = gains.copy()
    broken[0] = -50.0

    low, high = iqm_interval(gains)

    assert low < iqm(gains) < high
    assert iqm(broken) == pytest.approx(iqm(gains), abs=0.3)
    assert broken.mean() < 0  # and that is why it never goes alone


def test_no_failure_in_ten_seeds_still_allows_many() -> None:
    low, high = failure_interval(0, 10)

    assert low == 0.0
    assert high == pytest.approx(1 - 0.025**0.1)  # the share with which ten seeds in a row go well 2.5 % of the times


def test_the_interval_of_the_failures_by_its_definition() -> None:
    low, high = failure_interval(3, 10)

    assert stats.binom.sf(2, 10, low) == pytest.approx(0.025)
    assert stats.binom.cdf(3, 10, high) == pytest.approx(0.025)
    assert failure_interval(10, 10) == pytest.approx((0.025**0.1, 1.0))


def test_the_correction_of_holm_by_hand() -> None:
    # Smallest first: 0.01 by 4, 0.02 by 3, 0.03 by 2 and 0.04 by 1, and none below the one before.
    assert holm([0.04, 0.01, 0.03, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []
