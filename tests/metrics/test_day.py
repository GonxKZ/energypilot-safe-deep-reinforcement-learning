"""Every indicator of the day that the reward and the bill resolve by hand, always per home and week."""

import pytest

from tests.metrics.measure import measure
from tests.outcomes.days import SCRIPT, a_day, play

A_WEEK = 7.0  # days, and the example lasts one

# Row by row, six hours each: the meter reads 3, -3, 2.585 and 4.5 kW, the battery takes 1 and 0.5 and gives 2.415, and
# the car takes 2 and 1.5. The home uses 2, 0.5, 3 and 3 kW and its roof gives 4 in the second row.
BOUGHT_KWH = 6 * (3 + 2.585 + 4.5)
ENERGY = 6 * (0.10 * 3 + 0.06 * 3 + 0.50 * 2.585 + 0.20 * 4.5) + 8.0 * (0.10 - 0.02 + 0.50 + 0.20) / 4
WEAR = 0.06 * 6 * (1 + 0.5 + 2.415)
PEAK = 4.0 * 0.5 * 4.5
# The battery goes from 0.5 of its charge up to 0.905 and down to its reserve, 0.1. Only the way down spends life.
LIFE = 5.24e-4 * 0.805**2.03


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # Saving of energy less wear, peak and the 3.2 kWh that the car did not get, at 5 each.
        ("return", A_WEEK * (6 * (-0.1 + 0.03 + 0.5 * 0.415 - 0.2 * 1.5) - WEAR - 2 * 2.0 - 5 * 3.2)),
        ("cost", A_WEEK * (ENERGY + WEAR + PEAK)),
        ("energy_cost", A_WEEK * ENERGY),
        ("peak_cost", A_WEEK * PEAK),
        ("wear_cost", A_WEEK * WEAR),
        ("home_peak_kw", 4.5),
        ("community_peak_kw", 4.5),
        ("community_daily_peak_kw", 4.5),
        ("self_consumption", 1 - 3 / 4),
        ("self_sufficiency", 1 - BOUGHT_KWH / (6 * (2 + 0.5 + 3 + 3) + 6 * (2 + 1.5))),
        ("co2_kg", A_WEEK * 0.2 * BOUGHT_KWH),
        ("battery_cycles", A_WEEK * 6 * (1 + 0.5 + 2.415) / (2 * 20)),
        ("battery_life", A_WEEK * LIFE),
        ("battery_life_cost", A_WEEK * LIFE * 300 * 20),
        ("service_kwh", A_WEEK * 3.2),
        ("departures_met", 0.0),
        ("served", 1 - 3.2 / (6 * 8.5 + 6 * 0.8 * (2 + 1.5) + 3.2)),
        ("impossible_kwh", 0.0),
        ("request_kwh", 0.0),
        ("excess_kwh", 0.0),
        ("filter_share", 0.0),
        ("fallback_share", 0.0),
        ("filter_distance_kw", 0.0),
    ],
)
def test_a_day_by_hand(name: str, expected: float) -> None:
    bank = a_day()

    assert measure(name, play(bank, SCRIPT), bank) == pytest.approx([expected], abs=1e-12)


def test_the_parts_of_the_bill_add_up_to_it() -> None:
    bank = a_day()
    trace = play(bank, SCRIPT)

    parts = sum(measure(name, trace, bank)[0] for name in ("energy_cost", "peak_cost", "wear_cost"))

    assert parts == pytest.approx(measure("cost", trace, bank)[0])


def test_the_return_can_have_other_prices() -> None:
    bank = a_day()
    trace = play(bank, SCRIPT)

    usual, dearer = (measure("return", trace, bank, service_price=price)[0] for price in (5.0, 6.0))

    assert usual - dearer == pytest.approx(A_WEEK * 3.2)
