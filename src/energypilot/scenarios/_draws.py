"""What is drawn for each scenario. A number depends on the seed of its scenario and on what it is for, and on nothing else."""

import zlib
from collections.abc import Sequence

import numpy as np

from energypilot.contracts.arrays import Floats, Ints


def stream(seed: int, purpose: str) -> np.random.Generator:
    """The chance of one thing. Whoever draws another one, or stops drawing it, does not move this one."""
    return np.random.default_rng([seed, zlib.crc32(purpose.encode())])


def two_period_prices(seeds: Sequence[int], hour_of_day: Floats, day_of_week: Ints) -> Floats:
    """A price for some hours of the afternoon and another for the rest, [G, T]. Half of the tariffs are cheap at weekends."""
    prices = np.empty(hour_of_day.shape)
    for g, seed in enumerate(seeds):
        rng = stream(seed, "tariff")
        cheap, times_dearer = rng.uniform(0.12, 0.28), rng.uniform(1.6, 3.0)
        begins, hours = rng.integers(15, 19), rng.integers(3, 6)
        weekends_too = rng.random() < 0.5
        dear = (hour_of_day[g] >= begins) & (hour_of_day[g] < begins + hours) & (weekends_too | (day_of_week[g] < 5))
        prices[g] = np.where(dear, cheap * times_dearer, cheap)
    return prices


def between(seeds: Sequence[int], purpose: str, low: float, high: float, *each: int) -> Floats:
    """A number of the interval for each scenario, or as many as ``each`` says: [G, ...]."""
    return np.array([stream(seed, purpose).uniform(low, high, each) for seed in seeds])


def one_of(seeds: Sequence[int], purpose: str, options: Sequence[float], *each: int) -> Floats:
    """Like ``between``, with one of the options."""
    return np.array([stream(seed, purpose).choice(options, each) for seed in seeds])


def some_of(seeds: Sequence[int], purpose: str, count: int, wanted: int) -> Ints:
    """Which ``wanted`` of ``count`` things go to each scenario, [G, wanted]. None is repeated, unless there are too few."""
    return np.array([np.resize(stream(seed, purpose).permutation(count), wanted) for seed in seeds])
