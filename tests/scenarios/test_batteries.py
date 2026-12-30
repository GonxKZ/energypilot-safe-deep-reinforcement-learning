"""The battery of every home, by hand."""

import numpy as np
import pytest

from energypilot.scenarios._batteries import home_batteries
from tests.contracts.compare import assert_same
from tests.contracts.pieces import community


def test_it_is_the_one_of_the_invented_community() -> None:
    """So that what somebody learns with the demo is still true with the real homes."""
    usual = np.ones((12, 2))

    assert_same(home_batteries(capacity_times=usual, efficiency_times=usual, wear_price=0.06), community().batteries, "battery")


def test_a_bigger_one_holds_more_and_moves_the_same() -> None:
    fleet = home_batteries(capacity_times=np.array([[0.5, 2.0]]), efficiency_times=np.array([[0.9, 1.05]]), wear_price=0.1)

    assert fleet.capacity_kwh.tolist() == [[3.2, 12.8]]
    assert fleet.start_kwh[0] == pytest.approx([0.32, 1.28])  # what it never gives
    assert fleet.power_kw.tolist() == [[5.0, 5.0]]
    assert fleet.efficiency_scale.tolist() == [[0.9, 1.05]]
    assert fleet.wear_price.tolist() == [[0.1, 0.1]]
