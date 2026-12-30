"""A solar forecast for data that have none, as wrong as those that a weather service issues the day before.

Its error has two parts, because they matter for different reasons: how much energy the day will bring, and at what hours.
"""

from collections.abc import Sequence

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.scenarios._draws import stream

OF_THE_DAY, OF_THE_HOUR = 0.10, 0.22  # spread of the logarithm of each part
MEMORY = 0.4  # how much an hour resembles the one before


def issued_factor(seeds: Sequence[int], days: int) -> Floats:
    """What multiplies the real sun of each hour, [G, 24 · days]. It is about 1 on average, whatever the control does."""
    return np.array([_factor(stream(seed, "solar forecast"), days) for seed in seeds])


def _factor(rng: np.random.Generator, days: int) -> Floats:
    chance = rng.standard_normal((days, 1 + 24))  # day after day: a longer scenario begins like a shorter one
    day, hour = chance[:, :1], chance[:, 1:]
    for h in range(1, 24):  # every day begins without memory
        hour[:, h] = MEMORY * hour[:, h - 1] + (1 - MEMORY**2) ** 0.5 * hour[:, h]
    # The constants leave the mean at 1: half of the variance of each part.
    return np.exp(OF_THE_DAY * day - OF_THE_DAY**2 / 2 + OF_THE_HOUR * hour - OF_THE_HOUR**2 / 2).ravel()
