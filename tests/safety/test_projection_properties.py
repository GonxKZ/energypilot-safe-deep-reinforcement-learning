"""What has to be true of any request and any limits. Hypothesis looks for the case that breaks it."""

from dataclasses import replace
from math import inf, nan
from typing import Any

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from energypilot.contracts.arrays import Floats
from energypilot.contracts.safety import PowerLimits
from energypilot.safety.projection import project

MILLIWATT = 1e-6  # in kW
LEAST_KW = 1.4
SOME_POWER = st.floats(-30, 30)
ANY_POWER = SOME_POWER | st.sampled_from([0.0, nan, inf, -inf, 1e300, -1e300])
ANY_LIMIT = SOME_POWER | st.sampled_from([inf, -inf])

type Case = tuple[Floats, PowerLimits]


def exceeded(power: Floats, limits: PowerLimits) -> float:
    """The largest excess over any limit of the only community."""
    home, community = power.sum(-1), power.sum((-1, -2))
    pairs = [
        (power, limits.unit_low_kw, limits.unit_high_kw),
        (home, limits.home_low_kw, limits.home_high_kw),
        (community, limits.community_low_kw, limits.community_high_kw),
    ]
    return max(float(np.maximum(low - value, value - high).max()) for value, low, high in pairs)


@st.composite
def cases(draw: st.DrawFn, *, sensible: bool) -> Case:
    """From one to four homes with a battery and up to two devices. The limits are ``sensible`` if the least is under the most."""
    homes, units = draw(st.integers(1, 4)), draw(st.integers(1, 3))

    def some(elements: st.SearchStrategy[float], *shape: int) -> Floats:
        return draw(arrays(np.float64, (1, *shape), elements=elements))

    def pair(*shape: int) -> tuple[Any, Any]:
        if not sensible:
            return some(ANY_LIMIT, *shape), some(ANY_LIMIT, *shape)
        one, other = some(SOME_POWER | st.just(-inf), *shape), some(SOME_POWER | st.just(inf), *shape)
        return np.minimum(one, other), np.maximum(one, other)

    (low, high), home, community = pair(homes, units), pair(homes), pair()
    if sensible:  # a unit can always stop, and has some limit
        low, high = np.clip(low, -30, 0), np.clip(high, 0, 30)
    limits = PowerLimits(
        unit_low_kw=low,
        unit_high_kw=high,
        deadline_low_kw=some(SOME_POWER, homes, units - 1),
        home_low_kw=home[0],
        home_high_kw=home[1],
        community_low_kw=community[0],
        community_high_kw=community[1],
    )
    return some(ANY_POWER, homes, units), limits


@given(cases(sensible=False), st.booleans())
def test_there_is_always_a_finite_answer_and_what_it_exceeds_is_told(case: Case, deadline: bool) -> None:
    asked, limits = case

    power, excess = project(asked, limits, deadline=deadline, least_kw=np.full(limits.deadline_low_kw.shape, LEAST_KW))

    assert np.isfinite(power).all()
    assert excess.item() > 0 or (excess.item() == 0 and exceeded(power, limits) <= MILLIWATT)


@given(cases(sensible=True), st.booleans())
def test_there_is_an_excess_only_if_nothing_fits(case: Case, deadline: bool) -> None:
    asked, limits = case
    bottom, top = limits.unit_low_kw.sum(-1), limits.unit_high_kw.sum(-1)
    lacks = [
        (limits.home_low_kw - top).max(),
        (bottom - limits.home_high_kw).max(),
        (limits.community_low_kw - np.minimum(limits.home_high_kw, top).sum(-1)).max(),
        (np.maximum(limits.home_low_kw, bottom).sum(-1) - limits.community_high_kw).max(),
    ]

    _, excess = project(asked, limits, deadline=deadline)

    assert (excess.item() > 0) == (max(lacks) > 0) or abs(max(lacks)) < MILLIWATT


@given(cases(sensible=True))
def test_what_has_been_filtered_once_is_not_changed_again(case: Case) -> None:
    asked, limits = case
    least = np.full(limits.deadline_low_kw.shape, LEAST_KW)
    power, excess = project(asked, limits, deadline=False, least_kw=least)
    assume(excess.item() == 0)

    again, _ = project(power, limits, deadline=False, least_kw=least)

    np.testing.assert_allclose(again, power, rtol=0, atol=MILLIWATT)


@given(cases(sensible=True), st.booleans())
def test_no_charger_is_left_with_a_power_that_does_not_flow(case: Case, deadline: bool) -> None:
    asked, limits = case

    power, _ = project(asked, limits, deadline=deadline, least_kw=np.full(limits.deadline_low_kw.shape, LEAST_KW))

    devices = power[..., 1:]
    assert ((devices <= MILLIWATT) | (devices >= LEAST_KW - MILLIWATT)).all()


@given(cases(sensible=True), st.booleans())
def test_the_chargers_that_stop_exceed_nothing_if_nobody_has_to_consume(case: Case, deadline: bool) -> None:
    asked, limits = case
    limits = replace(limits, home_low_kw=np.full_like(limits.home_low_kw, -inf), community_low_kw=np.array([-inf]))

    _, excess = project(asked, limits, deadline=deadline, least_kw=np.full(limits.deadline_low_kw.shape, LEAST_KW))

    np.testing.assert_allclose(excess, project(asked, limits, deadline=False)[1], rtol=0, atol=MILLIWATT)
