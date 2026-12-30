"""What a home pays at the end, on the same day that the reward resolves by hand."""

from dataclasses import replace

import numpy as np
import pytest

from energypilot.outcomes.bill import bill, bill_terms
from tests.contracts.banks import still_bank, with_batteries, with_series
from tests.outcomes.days import SCRIPT, a_day, play


def test_the_bill_of_a_day_by_hand() -> None:
    bank = a_day()

    energy = 6 * (0.10 * 3 + 0.06 * 3 + 0.50 * 2.585 + 0.20 * 4.5)
    wear = 0.06 * 6 * (1 + 0.5 + 2.415)
    peak = 4.0 * 0.5 * 4.5
    spent = 8.0 * (0.10 - 0.02 + 0.50 + 0.20) / 4  # it began with 10 kWh in the battery and ends with the 2 of the reserve
    assert bill(play(bank, SCRIPT), bank).item() == pytest.approx(energy + wear + peak + spent)


def test_the_least_peak_is_paid_even_by_who_uses_nothing() -> None:
    bank = a_day()
    bank.series.load_kw[:] = bank.series.pv_kw[:] = 0.0

    assert bill(play(bank, [(0.0, 0.0)] * 4), bank).item() == pytest.approx(4.0 * 0.5 * 2.5)


def test_every_billing_period_pays_its_own_peak() -> None:
    bank = a_day()
    bank = with_series(
        bank, load_kw=np.array([0.0] * 4 + [3.0, 1.0, 1.0, 6.0] + [0.0] * 4)[:, None], buy=0.0, sell=0.0, pv_kw=0.0
    )
    bank.series.period_rows_left[0] = [5, 4, 3, 2, 1, *range(7, 0, -1)]

    assert bill(play(bank, [(0.0, 0.0)] * 4), bank).item() == pytest.approx(4.0 * 0.5 * (3.0 + 6.0))


def test_emptying_the_battery_at_the_end_saves_nothing() -> None:
    bank = with_series(still_bank(rows=2), load_kw=4.0)

    kept, emptied = (bill(play(bank, script), bank).item() for script in ([(0.0, 0.0)] * 2, [(0.0, 0.0), (-3.6, 0.0)]))

    assert kept == pytest.approx(0.25 * 8)
    assert emptied == pytest.approx(0.25 * (8 - 3.6 + 4))  # 4 kWh left the battery to give 3.6


def test_a_scenario_that_ends_before_the_others_pays_only_for_its_rows() -> None:
    bank = with_batteries(with_series(still_bank(scenarios=2, rows=4), load_kw=2.0), self_discharge_per_hour=0.1)
    bank.last_row[0] = 26

    both = bill(play(bank, [(0.0, 0.0)] * 4, copies=2), bank)[:, 0]

    lost = [5 * (1 - 0.9**rows) for rows in (2, 4)]
    assert both.tolist() == pytest.approx([0.25 * (4 + lost[0]), 0.25 * (8 + lost[1])])


def test_nobody_pays_a_peak_after_the_end() -> None:
    bank = replace(with_series(still_bank(scenarios=2, rows=4), load_kw=2.0), peak_price=np.full(2, 4.0))
    bank.last_row[0] = 26
    bank.series.period_rows_left[0, 24:27] = [3, 2, 1]  # the period closes in the row after the last one

    both = bill(play(bank, [(0.0, 0.0)] * 4, copies=2), bank)[:, 0]

    assert both.tolist() == pytest.approx([0.25 * 4 + 4 * 2, 0.25 * 8 + 4 * 2])


def test_the_terms_of_a_bill_are_told_apart() -> None:
    bank = a_day()

    terms = bill_terms(play(bank, SCRIPT), bank)

    spent = 8.0 * (0.10 - 0.02 + 0.50 + 0.20) / 4
    assert terms.energy.item() == pytest.approx(6 * (0.10 * 3 + 0.06 * 3 + 0.50 * 2.585 + 0.20 * 4.5) + spent)
    assert terms.wear.item() == pytest.approx(0.06 * 6 * (1 + 0.5 + 2.415))
    assert terms.peak.item() == pytest.approx(4.0 * 0.5 * 4.5)
