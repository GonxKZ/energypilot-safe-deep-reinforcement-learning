"""What is drawn for each scenario, and that one draw never moves another."""

from itertools import pairwise

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats
from energypilot.scenarios._draws import between, one_of, some_of, stream, two_period_prices

SEEDS = range(3000)
HOURS = np.arange(7 * 24.0)
WEEK = np.tile(HOURS % 24, (len(SEEDS), 1)), np.tile(HOURS // 24, (len(SEEDS), 1)).astype(np.int64)


def spread(values: Floats, low: float, high: float) -> bool:
    """Whether many numbers fill an interval by equal parts, and none is outside."""
    counts, _ = np.histogram(values, bins=10, range=(low, high))
    return bool(counts.sum() == values.size and 0.8 * counts.mean() < counts.min() and counts.max() < 1.2 * counts.mean())


def test_a_seed_gives_always_the_same_and_each_purpose_has_its_own_chance() -> None:
    assert stream(7, "tariff").random() == stream(7, "tariff").random()
    assert len({stream(seed, purpose).random() for seed in range(20) for purpose in ("tariff", "cars", "sun")}) == 60


def test_a_scenario_does_not_depend_on_those_that_are_built_with_it() -> None:
    alone, together = between([8], "sun", 0, 1, 4), between([7, 8, 9], "sun", 0, 1, 4)

    assert np.array_equal(alone[0], together[1])


def test_a_tariff_has_two_prices_and_the_dear_one_is_in_the_afternoon() -> None:
    prices = two_period_prices(SEEDS, *WEEK)

    cheap, dear = prices.min(1), prices.max(1)
    assert spread(cheap, 0.12, 0.28)
    assert spread(dear / cheap, 1.6, 3.0)
    assert (prices == np.where(prices > cheap[:, None], dear[:, None], cheap[:, None])).all()
    by_day = (prices > cheap[:, None]).reshape(-1, 7, 24)
    begins, hours = by_day[:, 0].argmax(1), by_day[:, 0].sum(1)
    assert set(begins.tolist()) == {15, 16, 17, 18}
    assert set(hours.tolist()) == {3, 4, 5}
    followed = (np.arange(24) >= begins[:, None]) & (np.arange(24) < (begins + hours)[:, None])
    assert (by_day[:, :5] == followed[:, None]).all()  # the same hours from Monday to Friday
    at_weekends = by_day[:, 5:].any((1, 2))
    assert (by_day[at_weekends, 5:] == followed[at_weekends][:, None]).all()
    assert at_weekends.mean() == pytest.approx(0.5, abs=0.03)


def test_what_is_between_two_numbers_is_drawn_for_each_scenario_and_each_home() -> None:
    drawn = between(SEEDS, "demand", 0.7, 1.3, 4)

    assert drawn.shape == (len(SEEDS), 4)
    assert spread(drawn, 0.7, 1.3)
    assert abs(np.corrcoef(drawn.T) - np.eye(4)).max() < 0.06
    assert between(SEEDS, "limit", 14.0, 14.0).tolist() == [14.0] * len(SEEDS)


def test_every_option_comes_out_as_often() -> None:
    drawn = one_of(SEEDS, "limits", (4.6, 5.75, 6.9), 4)

    assert drawn.shape == (len(SEEDS), 4)
    assert {option: round(float((drawn == option).mean()), 1) for option in (4.6, 5.75, 6.9)} == {4.6: 0.3, 5.75: 0.3, 6.9: 0.3}


def test_nobody_goes_twice_to_the_same_scenario_while_there_are_enough() -> None:
    chosen = some_of(SEEDS, "cars", 76, 4)

    assert chosen.shape == (len(SEEDS), 4)
    assert all(a < b for row in np.sort(chosen, 1).tolist() for a, b in pairwise(row))
    assert set(chosen.ravel().tolist()) == set(range(76))


def test_if_there_are_too_few_they_go_round() -> None:
    chosen = some_of(SEEDS, "appliances", 3, 4)

    assert all(set(row[:3]) == {0, 1, 2} and row[3] == row[0] for row in chosen.tolist())
    assert set(chosen[:, 0].tolist()) == {0, 1, 2}
