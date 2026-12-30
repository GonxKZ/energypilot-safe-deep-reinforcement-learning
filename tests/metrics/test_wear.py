"""The cycles of a battery, counted as the standard says, and the life they take."""

from collections import defaultdict

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from energypilot.metrics._rainflow import rainflow
from tests.contracts.banks import still_bank, with_batteries
from tests.metrics.measure import measure
from tests.outcomes.days import play


def counted(history: list[float]) -> dict[float, float]:
    """Cycles of every range, as in the tables of the standard."""
    cycles = rainflow(np.array(history))
    table: defaultdict[float, float] = defaultdict(float)
    for ranges, times in ((cycles.full, 1.0), (cycles.rises, 0.5), (cycles.falls, 0.5)):
        for one in ranges:
            table[round(float(one), 9)] += times
    return dict(table)


def test_the_example_of_astm_e1049() -> None:
    """Figure 6 of ASTM E1049-85 (2017), as told in ffpack.readthedocs.io and in the tests of github.com/iamlikeme/rainflow."""
    assert counted([-2, 1, -3, 5, -1, 3, -4, 4, -2]) == {3: 0.5, 4: 1.5, 6: 0.5, 8: 1.0, 9: 0.5}


def test_the_only_whole_cycle_of_the_example_is_the_one_inside_another() -> None:
    cycles = rainflow(np.array([-2.0, 1, -3, 5, -1, 3, -4, 4, -2]))

    assert cycles.full.tolist() == [4.0]
    assert cycles.rises.tolist() == [3.0, 8.0, 8.0]
    assert cycles.falls.tolist() == [4.0, 9.0, 6.0]


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        ([], {}),
        ([0.5], {}),
        ([0.5, 0.5, 0.5], {}),
        ([0.2, 0.9], {0.7: 0.5}),
        ([0.2, 0.4, 0.4, 0.9, 0.9], {0.7: 0.5}),  # a pause in the way is not another cycle
        ([0.5, 0.9, 0.1, 0.5], {0.4: 1.0, 0.8: 0.5}),
        ([0.0, 1.0, 0.0, 1.0, 0.0], {1.0: 2.0}),
    ],
)
def test_short_histories(history: list[float], expected: dict[float, float]) -> None:
    assert counted(history) == expected


@given(st.lists(st.integers(0, 20), max_size=40))
def test_no_way_up_or_down_is_lost(history: list[int]) -> None:
    """A whole cycle goes up and down once, so everything the battery moved is in the count."""
    walked = np.abs(np.diff(np.array(history, np.float64))).sum()

    assert sum(2 * one * times for one, times in counted([float(h) for h in history]).items()) == pytest.approx(walked)


def test_many_short_cycles_take_less_life_than_a_deep_one() -> None:
    bank = still_bank(rows=8)
    short = play(bank, [(2 / 0.9, 0.0), (-1.8, 0.0)] * 4)  # between 5 and 7 of its 10 kWh
    bank = with_batteries(bank, start_kwh=np.array([[1.0]]))
    deep = play(bank, [(4 / 0.9, 0.0)] * 2 + [(-3.6, 0.0)] * 2 + [(0.0, 0.0)] * 4)  # from 1 to 9 and back

    cycles = [measure("battery_cycles", trace, bank)[0] for trace in (short, deep)]
    assert cycles[0] == pytest.approx(cycles[1])
    # Eight hours are 1/21 of a week.
    assert measure("battery_life", deep, bank) == pytest.approx([21 * 5.24e-4 * 0.8**2.03])
    short_bank = still_bank(rows=8)
    assert measure("battery_life", short, short_bank) == pytest.approx([21 * 4 * 5.24e-4 * 0.2**2.03])


def test_only_the_way_down_spends_life() -> None:
    """Xu and others, arXiv 1707.04567, section III: a way down costs as much as the whole cycle, and a way up nothing."""
    empty, full = (with_batteries(still_bank(rows=2), start_kwh=np.array([[kwh]])) for kwh in (1.0, 9.0))
    up, down = play(empty, [(4 / 0.9, 0.0)] * 2), play(full, [(-3.6, 0.0)] * 2)

    assert measure("battery_life", up, empty) == [0.0]
    assert measure("battery_life", down, full) == pytest.approx([84 * 5.24e-4 * 0.8**2.03])


def test_only_the_homes_with_a_battery_count() -> None:
    size = np.array([[10.0, 0.0]])
    bank = still_bank(homes=2, rows=2)
    bank = with_batteries(bank, capacity_kwh=size, power_kw=size / 2, start_kwh=size / 2)
    trace = play(bank, [(2.0, 0.0), (-1.62, 0.0)])

    assert measure("battery_cycles", trace, bank) == pytest.approx([84 * 3.62 / 20])
    assert measure("battery_life", trace, bank) == pytest.approx([84 * 5.24e-4 * 0.18**2.03])
    # The cost, like the rest of the money, is per home and not per battery.
    assert measure("battery_life_cost", trace, bank) == pytest.approx([84 * 5.24e-4 * 0.18**2.03 * 300 * 10 / 2])


def test_without_batteries_there_is_no_wear_to_measure() -> None:
    nothing = np.zeros((1, 1))
    bank = with_batteries(still_bank(rows=1), capacity_kwh=nothing, power_kw=nothing, start_kwh=nothing)
    trace = play(bank, [(1.0, 0.0)])

    assert np.isnan(measure("battery_cycles", trace, bank)).all()
    assert np.isnan(measure("battery_life", trace, bank)).all()
    assert measure("battery_life_cost", trace, bank) == [0.0]
    assert measure("wear_cost", trace, bank) == [0.0]


def test_a_battery_that_stands_still_does_not_wear() -> None:
    bank = still_bank(rows=5)
    trace = play(bank, [(0.0, 0.0)] * 5)

    for name in ("battery_cycles", "battery_life", "battery_life_cost"):
        assert measure(name, trace, bank) == [0.0], name


def test_eighty_per_cent_cycles_last_what_the_article_says() -> None:
    """Xu and others, arXiv 1707.04567, section V: 3,000 cycles at 80 % of depth."""
    bank = with_batteries(still_bank(rows=4), start_kwh=np.array([[9.0]]))
    trace = play(bank, [(-3.6, 0.0)] * 2 + [(4 / 0.9, 0.0)] * 2)

    (life,) = measure("battery_life", trace, bank)

    assert 1 / (life * 4 / 168) == pytest.approx(3000, rel=0.002)
