"""Which options are worth it when two things matter at once."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from energypilot.statistics.pareto import front, hypervolume

CORNER = (10.0, 10.0)


def test_only_what_nothing_else_beats_in_both_is_in_the_front() -> None:
    points = np.array([[1.0, 9.0], [3.0, 4.0], [3.0, 5.0], [5.0, 5.0], [8.0, 1.0]])

    assert front(points).tolist() == [True, True, False, False, True]


def test_two_equal_points_are_both_in_the_front() -> None:
    assert front(np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 1.0]])).tolist() == [True, True, False]


def test_the_area_of_a_staircase_by_hand() -> None:
    points = np.array([[2.0, 7.0], [4.0, 5.0], [7.0, 2.0], [8.0, 8.0]])

    # From 2 to 4 it is 3 high, from 4 to 7 it is 5 and from 7 to 10 it is 8. The last point adds nothing.
    assert hypervolume(points, CORNER) == pytest.approx(2 * 3 + 3 * 5 + 3 * 8)


def test_what_is_beyond_the_corner_adds_nothing() -> None:
    assert hypervolume(np.array([[11.0, 1.0], [1.0, 11.0], [10.0, 0.0]]), CORNER) == 0.0
    assert hypervolume(np.zeros((0, 2)), CORNER) == 0.0


@given(st.lists(st.tuples(st.integers(0, 12), st.integers(0, 12)), max_size=12))
def test_the_area_is_that_of_the_squares_that_some_point_beats(points: list[tuple[int, int]]) -> None:
    beaten = sum(any(x <= i and y <= j for x, y in points) for i in range(10) for j in range(10))

    assert hypervolume(np.array(points, np.float64).reshape(-1, 2), CORNER) == pytest.approx(beaten)
