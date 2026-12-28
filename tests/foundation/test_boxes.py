"""The simplest safety layer: every unit inside its own limits, and what is still left over told aloud."""

from math import inf
from typing import Any

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Order
from energypilot.contracts.safety import PowerLimits, Ruling, SafetyCase, SafetyLayer
from energypilot.contracts.simulation import Start
from energypilot.registry import Choice
from energypilot.simulation.batch import BatchSimulator
from tests.contracts.banks import still_bank
from tests.contracts.doubles import NoForecast


def rule(
    requested: list[list[float]], home: tuple[float, float] = (-inf, inf), community: tuple[float, float] = (-inf, inf)
) -> Ruling:
    """What the layer decides for one community whose units can go from -3 to 5 kW."""
    asked: Floats = np.array([requested])
    homes, units = asked.shape[1:]
    limits = PowerLimits(
        unit_low_kw=np.full(asked.shape, -3.0),
        unit_high_kw=np.full(asked.shape, 5.0),
        deadline_low_kw=np.zeros((1, homes, units - 1)),
        home_low_kw=np.full((1, homes), home[0]),
        home_high_kw=np.full((1, homes), home[1]),
        community_low_kw=np.array([community[0]]),
        community_high_kw=np.array([community[1]]),
    )
    simulator = BatchSimulator(still_bank(homes=homes), NoForecast(), 1)
    simulator.place(np.array([0]), Start(scenario=np.array([0])))
    still: Any = np.zeros((1, homes))
    order = Order(battery_low_kw=still, battery_high_kw=still, device_kw=asked[..., 1:], trusted=np.array([True]))
    layer: SafetyLayer = Choice(name="boxes").make("energypilot.safety")
    layer.reset(np.array([0]))
    return layer.rule(SafetyCase(view=simulator.view(), order=order, requested_kw=asked, fallback_kw=None, limits=limits))


def test_what_fits_is_not_touched() -> None:
    ruling = rule([[5.0, -3.0], [0.0, 1.5]])

    assert ruling.power_kw.tolist() == [[[5.0, -3.0], [0.0, 1.5]]]
    assert (ruling.distance_kw.item(), ruling.residual_kw.item(), ruling.replaced.item()) == (0.0, 0.0, False)


def test_every_unit_is_cut_at_its_own_limits() -> None:
    ruling = rule([[8.0, -7.0]])

    assert ruling.power_kw.tolist() == [[[5.0, -3.0]]]
    assert ruling.distance_kw.item() == 5.0  # 3 kW less in one unit and 4 more in the other


@pytest.mark.parametrize(
    ("home", "community", "left"),
    [
        pytest.param((-inf, 8.0), (-inf, inf), 2.0, id="the first home takes 9 kW and the second 9"),
        pytest.param((-inf, inf), (-inf, 14.0), 4.0, id="the two together take 18"),
        pytest.param((-inf, 8.0), (-inf, 14.0), 4.0, id="cutting the excess of the community also cuts that of the homes"),
        pytest.param((10.0, inf), (-inf, inf), 2.0, id="below the least is excess too"),
        pytest.param((-inf, inf), (20.0, inf), 2.0, id="also for the community"),
    ],
)
def test_the_excess_it_does_not_avoid_is_told(home: tuple[float, float], community: tuple[float, float], left: float) -> None:
    assert rule([[5.0, 4.0], [4.0, 5.0]], home, community).residual_kw.item() == left
