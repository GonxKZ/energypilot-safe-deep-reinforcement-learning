"""Ten thousand random communities: the conditions that only the nearest power fulfils, and a solver of quadratic problems."""

from dataclasses import fields
from math import inf
from typing import Any

import numpy as np
import osqp  # pyright: ignore[reportMissingTypeStubs]
import pytest
import scipy.sparse as sp

from energypilot.contracts.arrays import Bools, Floats
from energypilot.contracts.safety import PowerLimits
from energypilot.safety.projection import project

TIGHT_KW = 1e-9
SHAPES = [(1, 3, 2000), (2, 4, 2000), (4, 3, 4000), (10, 3, 2000)]  # homes, units and cases


def drawn(homes: int, units: int, cases: int) -> tuple[Floats, PowerLimits]:
    """Requests and limits of the same size, so that in many cases several limits are reached at once. Something always fits."""
    rng = np.random.default_rng([homes, units])
    away = rng.random((cases, homes, units)) < 0.15  # a car that is not at home neither takes nor gives
    low = np.where(away, 0.0, -rng.uniform(0, 8, away.shape))
    return rng.uniform(-12, 12, away.shape), PowerLimits(
        unit_low_kw=low,
        unit_high_kw=np.where(away, 0.0, rng.uniform(0, 11, away.shape)),
        deadline_low_kw=np.zeros((cases, homes, units - 1)),
        home_low_kw=-rng.uniform(1, 12, (cases, homes)),
        home_high_kw=rng.uniform(1, 12, (cases, homes)),
        community_low_kw=np.where(rng.random(cases) < 0.2, -inf, -rng.uniform(1, 4.5 * homes, cases)),
        community_high_kw=np.where(rng.random(cases) < 0.2, inf, rng.uniform(1, 4.5 * homes, cases)),
    )


def at(value: Floats, limit: Floats) -> Bools:
    return np.abs(value - limit) <= TIGHT_KW


def sums(power: Floats) -> tuple[Floats, Floats]:
    return power.sum(-1), power.sum((-1, -2))


def distance_from_optimal(asked: Floats, power: Floats, limits: PowerLimits) -> Floats:
    """How far each case is from the conditions of Karush, Kuhn and Tucker, in kW, without knowing its multipliers.

    What a unit yields, ``asked - power``, is the cut of its home, unless the unit is at a limit: then it may have yielded
    more, at the upper one, or less, at the lower one. So each home has an interval of cuts, and the community another one,
    built with those of the homes in the same way. If none of them is empty, the power is the nearest one.
    """
    low, high = limits.unit_low_kw, limits.unit_high_kw
    home, community = sums(power)
    outside = np.max([(low - power).max((1, 2)), (power - high).max((1, 2))], axis=0)
    outside = np.max([outside, (limits.home_low_kw - home).max(1), (home - limits.home_high_kw).max(1)], axis=0)
    outside = np.max([outside, limits.community_low_kw - community, community - limits.community_high_kw], axis=0)

    yielded = asked - power
    from_home = np.where(at(power, high), -inf, yielded).max(-1)  # the cut is at least this, and at most the next
    to_home = np.where(at(power, low), inf, yielded).min(-1)
    from_all = np.where(at(home, limits.home_high_kw), -inf, from_home).max(-1)
    to_all = np.where(at(home, limits.home_low_kw), inf, to_home).min(-1)
    # Nobody cuts anything from outside: the cut of the community is zero, unless it is at a limit.
    from_all = np.where(at(community, limits.community_low_kw), from_all, np.maximum(from_all, 0.0))
    to_all = np.where(at(community, limits.community_high_kw), to_all, np.minimum(to_all, 0.0))
    return np.max([outside, (from_home - to_home).max(-1), from_all - to_all], axis=0)


@pytest.mark.parametrize(("homes", "units", "cases"), SHAPES)
def test_it_fulfils_the_conditions_of_the_nearest_power(homes: int, units: int, cases: int) -> None:
    asked, limits = drawn(homes, units, cases)

    power, excess = project(asked, limits, deadline=False)

    assert distance_from_optimal(asked, power, limits).max() <= TIGHT_KW
    assert (excess == 0.0).all()


def test_the_cases_reach_the_limits_in_every_way() -> None:
    """Otherwise, the other tests would say little: here are none, one kind and several kinds of limits at once."""
    asked, limits = drawn(4, 3, 4000)
    power, _ = project(asked, limits, deadline=False)
    home, community = sums(power)

    of_units = (at(power, limits.unit_low_kw) | at(power, limits.unit_high_kw)).any((1, 2))
    tops, bottoms = at(home, limits.home_high_kw).any(1), at(home, limits.home_low_kw).any(1)
    top, bottom = at(community, limits.community_high_kw), at(community, limits.community_low_kw)
    ways = [of_units & ~(tops | bottoms | top | bottom), tops & ~(top | bottom), bottoms & ~(top | bottom)]
    ways += [top & ~(tops | bottoms), bottom & ~(tops | bottoms), top & tops & bottoms, bottom & tops & bottoms]
    assert min(way.sum() for way in ways) >= 20


@pytest.mark.parametrize("wrong", ["scaled", "less", "outside"])
def test_the_conditions_tell_apart_what_is_only_almost_the_nearest(wrong: str) -> None:
    asked, limits = drawn(4, 3, 500)
    power, _ = project(asked, limits, deadline=False)
    changed = {"scaled": 0.999 * power, "less": power - 1e-6 * (power > 0), "outside": power + 1e-6}[wrong]

    assert np.median(distance_from_optimal(asked, changed, limits)) > 1e-7


@pytest.mark.parametrize(("homes", "units", "cases"), SHAPES)
def test_a_solver_of_quadratic_problems_finds_the_same(homes: int, units: int, cases: int) -> None:
    asked, limits = drawn(homes, units, cases)
    power, _ = project(asked, limits, deadline=False)

    assert np.abs(power - solved(asked, limits)).max() <= 1e-6


def solved(asked: Floats, limits: PowerLimits) -> Floats:
    """The same problem in the hands of OSQP, which knows nothing about homes: only a matrix and its limits."""
    cases, homes, units = asked.shape
    one: Any = sp.eye(homes * units, format="csc")
    of_home: Any = sp.kron(sp.eye(homes), np.ones((1, units)))
    rows: Any = sp.vstack([one, of_home, np.ones((1, homes * units))], format="csc")
    low = np.column_stack([limits.unit_low_kw.reshape(cases, -1), limits.home_low_kw, limits.community_low_kw])
    high = np.column_stack([limits.unit_high_kw.reshape(cases, -1), limits.home_high_kw, limits.community_high_kw])
    solver: Any = osqp.OSQP()  # pyright: ignore[reportUnknownMemberType]
    exact = {"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 200_000, "polishing": True, "warm_starting": False}
    solver.setup(P=one, q=-asked[0].ravel(), A=rows, l=low[0], u=high[0], verbose=False, **exact)
    found = np.empty_like(asked)
    for n in range(cases):
        solver.update(q=-asked[n].ravel(), l=low[n], u=high[n])
        answer = solver.solve(raise_error=True)
        found[n] = answer.x.reshape(homes, units)
    return found


def test_a_community_does_not_depend_on_its_neighbours_in_the_batch() -> None:
    asked, limits = drawn(4, 3, 50)
    together, _ = project(asked, limits, deadline=False)

    for n in range(50):
        alone = PowerLimits(**{field.name: getattr(limits, field.name)[n : n + 1] for field in fields(PowerLimits)})
        assert np.array_equal(project(asked[n : n + 1], alone, deadline=False)[0][0], together[n])
