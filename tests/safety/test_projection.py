"""The nearest power that fits, in cases small enough to be solved by hand. The first unit of a home is its battery."""

from math import inf, nan
from typing import Any

import numpy as np
import pytest

from energypilot.contracts.safety import PowerLimits
from energypilot.safety.projection import project
from tests.safety.rooms import room


def decided(asked: Any, limits: PowerLimits, *, deadline: bool = False, least: Any = 0.0) -> tuple[Any, float]:
    """Powers of the only community, as nested lists, and its excess."""
    least_kw = np.broadcast_to(np.asarray(least, np.float64), limits.deadline_low_kw.shape)
    power, excess = project(np.array([asked], np.float64), limits, deadline=deadline, least_kw=least_kw)
    return power[0].tolist(), excess.item()


def test_the_case_solved_by_hand() -> None:
    """Three limits at once: 6 kW in each home and 8.5 in the community. nu = 1.25, mu_1 = 0.25 and mu_2 = 0."""
    limits = room(homes=2, home=(-6.0, 6.0), community=(-8.5, 8.5))

    assert decided([[5.0, 4.0], [6.0, -1.0]], limits) == ([[3.5, 2.5], [4.75, -2.25]], 0.0)


def test_what_fits_is_not_touched() -> None:
    limits = room(homes=2, home=(-1.0, 6.0), community=(-2.0, 4.1))

    assert decided([[1.1, 2.3], [0.7, -1.7]], limits) == ([[1.1, 2.3], [0.7, -1.7]], 0.0)


@pytest.mark.parametrize(
    ("asked", "limits", "power"),
    [
        pytest.param([9.0, -7.0], room(), [5.0, -3.0], id="each unit at its own limit"),
        pytest.param([4.0, 3.0], room(home=(-inf, 5.0)), [3.0, 2.0], id="both give the same"),
        pytest.param([5.0, -2.0], room(home=(-inf, 1.0)), [4.0, -3.0], id="and a unit may give more than what is taken"),
        pytest.param([-2.0, 0.0], room(home=(1.0, inf)), [-0.5, 1.5], id="the least of a home raises them"),
        pytest.param([4.0, 3.0], room(home=(-inf, 6.0), community=(-inf, 5.0)), [3.0, 2.0], id="a community of one home"),
    ],
)
def test_the_powers_of_a_home(asked: list[float], limits: PowerLimits, power: list[float]) -> None:
    assert decided([asked], limits) == ([power], 0.0)


def test_two_milliwatts_too_much_are_corrected_as_well() -> None:
    limits = room(home=(-inf, 5.0))

    assert decided([[4.0, 1.000002]], limits) == ([pytest.approx([3.999999, 1.000001], abs=1e-9)], 0.0)


# In this order: the limits of the equipment, those of the connection and the deadlines -----------------------------------


@pytest.mark.parametrize(
    ("limits", "power", "excess"),
    [
        pytest.param(room(low=[-3.0, 0.0], home=(-inf, -4.0)), [-3.0, 0.0], 1.0, id="the demand alone is too much"),
        pytest.param(room(high=[0.0, 5.0], home=(7.0, inf)), [0.0, 5.0], 2.0, id="there is more sun than they can take"),
        pytest.param(room(home=(4.0, 1.0)), [0.5, 0.5], 3.0, id="with contradictory limits, the most rules"),
        pytest.param(room(home=(-inf, 1.0), community=(4.0, inf)), [0.5, 0.5], 3.0, id="a home, before the community"),
        pytest.param(room(home=(-inf, -inf)), [-3.0, -3.0], inf, id="nothing is ever little enough"),
        pytest.param(room(low=[2.0, -3.0], high=[1.0, 5.0]), [1.0, 1.0], 1.0, id="contradictory limits of a unit"),
        pytest.param(room(low=[2.0, -3.0], high=[1.0, 5.0], home=(-inf, -5.0)), [1.0, -3.0], 3.0, id="the rest still help"),
    ],
)
def test_what_does_not_fit_is_told_and_the_equipment_never_yields(limits: PowerLimits, power: list[float], excess: float) -> None:
    assert decided([[1.0, 1.0]], limits) == ([power], excess)


def test_the_contradictory_limits_of_a_home_do_not_disturb_another() -> None:
    limits = room(homes=2, home=([4.0, -inf], [1.0, inf]))

    assert decided([[1.0, 1.0], [-3.0, -3.0]], limits) == ([[0.5, 0.5], [-3.0, -3.0]], 3.0)


def car(*, needs: Any, room_kw: Any, battery_low: float = 0.0, homes: int = 1, common_kw: float = inf) -> PowerLimits:
    """Homes with a battery and a car of up to 7 kW that has to take ``needs`` now, or it will not be ready in time."""
    limits = room(homes=homes, low=[battery_low, 0.0], high=[5.0, 7.0], home=(-inf, room_kw), community=(-inf, common_kw))
    limits.deadline_low_kw[0, :, 0] = needs
    return limits


@pytest.mark.parametrize(
    ("asked", "limits", "power"),
    [
        pytest.param([[3.0, 0.0]], car(needs=4.0, room_kw=5.0), [[1.0, 4.0]], id="it is met if it fits"),
        pytest.param([[0.0, 6.0]], car(needs=4.0, room_kw=9.0), [[0.0, 6.0]], id="more than it needs is fine"),
        pytest.param([[0.0, 0.0]], car(needs=7.0, room_kw=5.0, battery_low=-2.0), [[-2.0, 7.0]], id="the battery helps"),
        pytest.param([[4.0, 0.0]], car(needs=7.0, room_kw=5.0), [[0.0, 5.0]], id="it takes what there is when it does not fit"),
        pytest.param(
            [[0.0, 0.0]] * 2, car(needs=7.0, room_kw=[5.0, 8.0], homes=2), [[0.0, 5.0], [0.0, 7.0]], id="only one home gives way"
        ),
        pytest.param(
            [[0.0, 0.0]] * 2, car(needs=7.0, room_kw=9.0, homes=2, common_kw=10.0), [[0.0, 5.0]] * 2, id="two cars share the lack"
        ),
    ],
)
def test_a_deadline_gives_way_only_by_what_does_not_fit(asked: Any, limits: PowerLimits, power: Any) -> None:
    assert decided(asked, limits, deadline=True) == (power, 0.0)


def test_nobody_looks_at_the_deadlines_without_asking() -> None:
    assert decided([[3.0, 0.0]], car(needs=4.0, room_kw=5.0)) == ([[3.0, 0.0]], 0.0)


# Chargers that do not start below their least power ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asked", "limits", "power"),
    [
        pytest.param([0.0, 7.0, 7.0], {"home": (-inf, 2.0)}, [0.0, 0.0, 2.0], id="one of two leaves its room to the other"),
        pytest.param([0.0, 5.0, 3.0], {"home": (-inf, 3.4)}, [0.0, 3.4, 0.0], id="the one that has less"),
        pytest.param([0.0, 7.0, 0.0], {"home": (-inf, 1.0)}, [0.0, 0.0, 0.0], id="alone, it stops"),
        # In floating point, 5.7 minus the 4.3 that are too much is a hair less than 1.4.
        pytest.param([0.0, 5.7, 0.0], {"home": (-inf, 1.4)}, [0.0, 1.4, 0.0], id="with just enough, it does not"),
        pytest.param([0.0, 0.0, 0.0], {"home": (1.0, inf)}, [0.0, 0.0, 1.4], id="one starts if the home has to consume"),
        pytest.param([0.0, 0.0, 0.0], {"home": (1.0, inf), "high": [5.0, 7.0, 7.0]}, [1.0, 0.0, 0.0], id="unless a battery can"),
        pytest.param(
            [0.0, 0.0, 0.0], {"home": (1.0, inf), "high": [0.0, 1.0, 0.0]}, [0.0, 0.0, 0.0], id="unless it cannot start"
        ),
        pytest.param([0.0, 0.0, 0.0], {"home": (1.0, 1.1)}, [0.0, 0.0, 1.4], id="starting exceeds less than stopping"),
        pytest.param([0.0, 0.0, 0.0], {"home": (0.5, 0.6)}, [0.0, 0.0, 0.0], id="stopping exceeds less than starting"),
    ],
)
def test_nobody_is_left_with_a_power_that_does_not_flow(asked: list[float], limits: dict[str, Any], power: list[float]) -> None:
    """A battery that cannot move, unless told otherwise, and two chargers that take from 1.4 to 7 kW or nothing."""
    chosen: dict[str, Any] = {"low": 0.0, "high": [0.0, 7.0, 7.0]} | limits

    got, _ = decided([asked], room(units=3, **chosen), least=1.4)

    assert got == [pytest.approx(power, abs=1e-9)]


def test_a_car_that_has_stopped_can_still_give_energy() -> None:
    """The second home has to take from 1 to 1.1 kW. Its first car would need 4.2, and the other one takes 1.4.

    The first home exceeds its limit whatever happens, so that is not a reason to start a car in the second.
    """
    limits = room(
        homes=2,
        units=3,
        low=[[0.0, 0.0, 0.0], [0.0, -3.0, 0.0]],
        high=[[0.0, 0.0, 0.0], [0.0, 7.0, 7.0]],
        home=([-inf, 1.0], [-1.0, 1.1]),
    )

    power, excess = decided([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]], limits, least=[4.2, 1.4])

    assert power == [[0.0, 0.0, 0.0], pytest.approx([0.0, -0.3, 1.4])]
    assert excess == pytest.approx(1.0)


def test_the_charger_that_goes_on_gets_what_its_deadline_lacks() -> None:
    limits = room(units=3, low=0.0, high=[0.0, 7.0, 7.0], home=(-inf, 2.0), deadline=3.0)

    assert decided([[0.0, 0.0, 0.0]], limits, deadline=True, least=1.4) == ([[0.0, 0.0, 2.0]], 0.0)


def test_a_unit_that_cannot_stop_is_not_stopped() -> None:
    limits = room(low=[0.0, 1.0], high=[0.0, 7.0], home=(-inf, 1.2))

    assert decided([[0.0, 7.0]], limits, least=1.4) == ([pytest.approx([0.0, 1.2])], 0.0)


# What nobody should ask for ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asked", "limits", "power"),
    [
        pytest.param([inf, 2.0], room(home=(-inf, 6.0)), [5.0, 1.0], id="the infinite one yields last"),
        pytest.param([-inf, 2.0], room(home=(0.0, inf)), [-3.0, 3.0], id="downwards too"),
        pytest.param([inf, inf], room(home=(-inf, 6.0)), [3.0, 3.0], id="two of them yield the same"),
        pytest.param([1e300, -1e300], room(home=(-inf, 1.0)), [4.0, -3.0], id="as large as a number can be"),
        pytest.param([nan, 2.0], room(home=(-inf, 6.0)), [0.0, 2.0], id="what is not a number asks for nothing"),
        pytest.param([1.0, 2.0], room(low=-inf, high=inf, home=(-inf, 1.0)), [0.0, 1.0], id="units without limits"),
    ],
)
def test_strange_requests_have_an_answer(asked: list[float], limits: PowerLimits, power: list[float]) -> None:
    got, excess = decided([asked], limits)

    assert (got, excess) == ([pytest.approx(power, abs=1e-9)], 0.0)


def test_each_community_has_its_own_answer() -> None:
    limits = room(home=(-inf, 5.0))
    twice = PowerLimits(**{name: np.repeat(getattr(limits, name), 2, axis=0) for name in PowerLimits.__dataclass_fields__})

    power, _ = project(np.array([[[4.0, 3.0]], [[1.0, 0.0]]]), twice, deadline=False)

    assert power.tolist() == [[[3.0, 2.0]], [[1.0, 0.0]]]


def test_it_changes_nothing_of_what_it_is_given() -> None:
    limits = room(units=3, low=0.0, high=[0.0, 7.0, 7.0], home=(-inf, 2.0), deadline=3.0)
    asked, least = np.array([[[0.0, 7.0, 7.0]]]), np.full((1, 1, 2), 1.4)
    given = [asked, least, *(getattr(limits, name) for name in PowerLimits.__dataclass_fields__)]
    before = [array.copy() for array in given]

    project(asked, limits, deadline=True, least_kw=least)

    assert all(np.array_equal(array, old) for array, old in zip(given, before, strict=True))
