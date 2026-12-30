"""Fronts of two things that have to be small, like cost and peak."""

import numpy as np

from energypilot.contracts.arrays import Bools, Floats


def front(points: Floats) -> Bools:
    """Which of the points, [P, 2], are not beaten: no other one is at least as good in both and better in one."""
    no_worse = (points[None] <= points[:, None]).all(-1)
    better = (points[None] < points[:, None]).any(-1)
    beaten: Bools = (no_worse & better).any(1)
    return ~beaten


def hypervolume(points: Floats, corner: tuple[float, float]) -> float:
    """Area that the points beat, up to a corner chosen before looking at them. It grows with a better or wider front."""
    inside = points[(points < corner).all(-1)]
    best = inside[front(inside)]
    best = best[np.argsort(best[:, 0])]
    ends = np.append(best[1:, 0], corner[0])
    return float(((ends - best[:, 0]) * (corner[1] - best[:, 1])).sum())
