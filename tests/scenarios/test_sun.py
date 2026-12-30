"""The solar forecast that is made up for the data that have none is as wrong as those that a weather service gave.

From June of 2024 to May of 2026, what Open-Meteo had said the day before about Austin, Burlington and Hayward was wrong by
0.187 of the mean sun: by 0.119 because of the energy of the day, and by 0.163 because of its hours.
"""

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats
from energypilot.scenarios._sun import issued_factor
from tests.scenarios.conftest import Data

SIMILAR = {"in all": (0.17, 0.21), "energy of the day": (0.10, 0.14), "hours of the day": (0.13, 0.18)}


def mistakes(real: Floats, told: Floats) -> dict[str, float]:
    """Mean error, as a part of the mean sun, in the hours when there is or was told to be some. By days, [days, 24]."""
    light = (real > 0.02) | (told > 0.02)  # kW for each kW of the roof
    some = real.sum(1) > 0
    right_day = np.ones(real.shape[0])
    right_day[some] = told[some].sum(1) / real[some].sum(1)
    scaled = real * right_day[:, None]  # the sun that there was, with the energy that was told

    def part(error: Floats) -> float:
        return float(abs(error[light]).mean() / real[light].mean())

    return {"in all": part(told - real), "energy of the day": part(scaled - real), "hours of the day": part(told - scaled)}


def test_it_is_as_wrong_as_the_real_ones_in_the_three_ways(data: Data) -> None:
    bank = data.bank(bank="train")
    b = bank.homes[0].index("building-5")  # with 4 kW on its roof, and in most of the communities
    chosen = [g for g, homes in enumerate(bank.homes) if homes[b] == "building-5"]
    rows = slice(24, -24)

    found = mistakes(
        *(x[chosen][:, rows, b].reshape(-1, 24) / 4.0 for x in (bank.series.pv_kw, bank.series.pv_issued_kw)),
    )

    for name, (low, high) in SIMILAR.items():
        assert low < found[name] < high, f"{name}: {found[name]:.3f}"


def test_the_sky_is_the_same_for_all_the_homes_and_the_night_is_dark(data: Data) -> None:
    x = data.bank(bank="validation").series

    dark = x.pv_kw == 0
    factor = np.divide(x.pv_issued_kw, x.pv_kw, out=np.ones_like(x.pv_kw), where=~dark)

    assert dark.any()
    assert (x.pv_issued_kw[dark] == 0).all()
    lit = (~dark).all(-1)
    assert factor[lit] == pytest.approx(np.repeat(factor[lit][:, :1], 4, axis=1))


def test_it_neither_promises_too_much_nor_too_little() -> None:
    factor = issued_factor(range(2000), 8)

    assert factor.shape == (2000, 192)
    assert factor.mean() == pytest.approx(1.0, abs=0.005)
    assert np.log(factor).std() == pytest.approx(np.hypot(0.10, 0.22), abs=0.005)


def test_an_hour_resembles_the_one_before_and_a_day_begins_again() -> None:
    hour = np.log(issued_factor(range(4000), 2))
    hour -= hour.mean(0)

    def alike(a: int, b: int) -> float:
        return float(np.corrcoef(hour[:, a], hour[:, b])[0, 1])

    day, own = 0.10**2, 0.22**2
    assert alike(10, 11) == pytest.approx((day + 0.4 * own) / (day + own), abs=0.04)
    assert alike(10, 20) == pytest.approx(day / (day + own), abs=0.04)
    assert alike(23, 24) == pytest.approx(0.0, abs=0.04)


def test_the_error_of_a_day_depends_on_its_scenario_and_on_which_day_it_is() -> None:
    longer, another = issued_factor([7, 8], 5), issued_factor([8], 3)

    assert (issued_factor([7], 3) == longer[:1, : 3 * 24]).all()
    assert (another == longer[1:, : 3 * 24]).all()
    assert len(set(longer.ravel().tolist())) == longer.size
