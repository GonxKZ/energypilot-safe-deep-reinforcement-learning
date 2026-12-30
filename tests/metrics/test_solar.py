"""How much sun stays at home and how much of the demand the grid does not see."""

import numpy as np
import pytest

from tests.contracts.banks import still_bank, with_series
from tests.metrics.measure import measure
from tests.outcomes.days import play


def test_without_a_roof_there_is_no_self_consumption() -> None:
    bank = with_series(still_bank(rows=2), load_kw=1.0)

    assert np.isnan(measure("self_consumption", play(bank, [(0.0, 0.0)] * 2), bank)).all()


def test_without_demand_there_is_no_self_sufficiency() -> None:
    bank = with_series(still_bank(rows=2), pv_kw=1.0)

    assert np.isnan(measure("self_sufficiency", play(bank, [(0.0, 0.0)] * 2), bank)).all()


def test_the_sun_that_goes_into_the_battery_is_not_spilled() -> None:
    bank = with_series(still_bank(rows=1), pv_kw=4.0, load_kw=1.0)

    assert measure("self_consumption", play(bank, [(0.0, 0.0)]), bank) == pytest.approx([1 / 4])
    assert measure("self_consumption", play(bank, [(2.0, 0.0)]), bank) == pytest.approx([3 / 4])


def test_during_a_power_cut_the_sun_that_nobody_uses_is_lost() -> None:
    bank = with_series(still_bank(rows=1), pv_kw=4.0, load_kw=1.0, grid_up=False)

    assert measure("self_consumption", play(bank, [(0.0, 0.0)]), bank) == pytest.approx([1 / 4])


def test_the_demand_that_a_power_cut_leaves_without_supply_is_not_self_sufficiency() -> None:
    bank = with_series(still_bank(rows=2), load_kw=2.0, grid_up=np.arange(50)[:, None] != 24)

    # In the first row the battery gives 1 of the 2 kWh, and the rest is missed. In the second one all is bought.
    trace = play(bank, [(-1.0, 0.0), (0.0, 0.0)])

    assert measure("self_sufficiency", trace, bank) == pytest.approx([1 / 3])


def test_every_home_has_its_own_meter() -> None:
    bank = still_bank(homes=2, rows=1)
    bank.series.load_kw[0, 24, 0] = 3.0
    bank.series.pv_kw[0, 24, 1] = 2.0
    trace = play(bank, [(0.0, 0.0)])

    assert measure("self_consumption", trace, bank) == [0.0]
    assert measure("self_sufficiency", trace, bank) == [0.0]
