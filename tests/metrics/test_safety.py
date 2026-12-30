"""How often the filter and the fallback decide, and how long a control thinks."""

from dataclasses import replace

import numpy as np
import pytest

from tests.contracts.banks import still_bank
from tests.metrics.measure import Part, measure, play_with
from tests.outcomes.days import play


def test_how_often_and_how_much_the_filter_corrects() -> None:
    bank = still_bank(rows=4)
    trace = play_with(Part([1.0, 0.5, 0.0, 1.0]), bank, [(2.0, 0.0)] * 4)

    assert measure("filter_share", trace, bank) == [0.5]
    assert measure("fallback_share", trace, bank) == [0.25]  # this layer says that it was replaced when it does nothing
    assert measure("filter_distance_kw", trace, bank) == pytest.approx([(1 + 2) / 4])


def test_a_correction_below_a_watt_is_rounding() -> None:
    bank = still_bank(rows=2)
    trace = play_with(Part([1 - 0.0004, 1 - 0.0006]), bank, [(2.0, 0.0)] * 2)

    assert measure("filter_share", trace, bank) == [0.5]


def test_the_time_of_a_decision_is_told_by_home() -> None:
    bank = still_bank(homes=2, rows=101)
    trace = play(bank, [(0.0, 0.0)] * 101)
    trace = replace(trace, decision_ms=np.arange(101.0)[:, None])

    assert measure("decision_ms", trace, bank) == [25.0]
    assert measure("decision_ms_p95", trace, bank) == [47.5]
