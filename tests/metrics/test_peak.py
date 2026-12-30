"""The highest power of the homes and of the community, and what a single maximum hides."""

import numpy as np
import pytest

from tests.contracts.banks import still_bank, with_series
from tests.metrics.measure import measure
from tests.outcomes.days import play


def test_the_peak_of_the_community_is_not_the_sum_of_those_of_the_homes() -> None:
    bank = still_bank(homes=2, rows=2)
    bank.series.load_kw[0, 24:26] = [[3.0, 1.0], [1.0, 4.0]]
    trace = play(bank, [(0.0, 0.0)] * 2)

    assert measure("home_peak_kw", trace, bank) == pytest.approx([(3 + 4) / 2])
    assert measure("community_peak_kw", trace, bank) == pytest.approx([1 + 4])


def test_what_a_home_sells_makes_room_in_the_community() -> None:
    bank = still_bank(homes=2, rows=1)
    bank.series.load_kw[0, 24, 0] = 3.0
    bank.series.pv_kw[0, 24, 1] = 2.0
    trace = play(bank, [(0.0, 0.0)])

    assert measure("home_peak_kw", trace, bank) == pytest.approx([(3 + 0) / 2])
    assert measure("community_peak_kw", trace, bank) == pytest.approx([1.0])


def test_the_peaks_of_every_day_are_averaged() -> None:
    bank = still_bank(rows=72)
    bank.series.load_kw[0, [30, 53, 80], 0] = [6.0, 2.0, 1.0]  # one of each day

    trace = play(bank, [(0.0, 0.0)] * 72)

    assert measure("community_daily_peak_kw", trace, bank) == pytest.approx([3.0])


def test_the_99th_percentile_forgets_a_peak_of_one_hour() -> None:
    bank = with_series(still_bank(rows=201), load_kw=1.0)
    bank.series.load_kw[0, 100, 0] = 9.0

    trace = play(bank, [(0.0, 0.0)] * 201)

    assert measure("community_peak_kw", trace, bank) == pytest.approx([9.0])
    assert measure("community_p99_kw", trace, bank) == pytest.approx([1.0])


def test_who_only_sells_has_no_peak() -> None:
    bank = with_series(still_bank(rows=24), pv_kw=2.0)
    trace = play(bank, [(0.0, 0.0)] * 24)

    for name in ("home_peak_kw", "community_peak_kw", "community_daily_peak_kw", "community_p99_kw"):
        assert measure(name, trace, bank) == [0.0], name


def test_a_scenario_that_ends_before_the_others_only_answers_for_its_days() -> None:
    bank = still_bank(scenarios=2, rows=48)
    bank.series.load_kw[:] = (5.0 + bank.series.day_of_week)[..., None]
    bank.last_row[0] = 48
    trace = play(bank, [(0.0, 0.0)] * 48, copies=2)

    assert measure("community_daily_peak_kw", trace, bank) == pytest.approx([6.0, (6 + 7) / 2])
    assert measure("community_peak_kw", trace, bank) == pytest.approx([6.0, 7.0])
    assert np.isfinite(measure("community_p99_kw", trace, bank)).all()
