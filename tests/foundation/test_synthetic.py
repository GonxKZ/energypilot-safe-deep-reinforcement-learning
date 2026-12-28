"""The invented community: the same for the same seed, and complete enough to try any control."""

from dataclasses import fields
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from energypilot.contracts.scenario import ScenarioBank
from energypilot.registry import Choice
from tests.contracts.banks import APPLIANCE, CAR
from tests.contracts.check_banks import check_bank


def community(**settings: Any) -> ScenarioBank:
    bank: ScenarioBank = Choice(name="synthetic", settings=settings).make("energypilot.scenarios")
    return bank


def arrays(bank: ScenarioBank, scenario: int) -> dict[str, Any]:
    """Every series and session of one scenario."""
    parts = (bank.series, bank.devices)
    return {f.name: getattr(part, f.name)[scenario] for part in parts for f in fields(part) if f.name != "kind"}


def test_the_same_settings_give_the_same_community() -> None:
    first, again, other = community(seed=3), community(seed=3), community(seed=4)

    assert first.fingerprint == again.fingerprint != other.fingerprint
    for name, values in arrays(first, 1).items():
        np.testing.assert_array_equal(values, arrays(again, 1)[name], err_msg=name)
    assert not np.array_equal(first.series.load_kw, other.series.load_kw)


def test_asking_for_more_scenarios_does_not_change_the_first_ones() -> None:
    few, many = community(scenarios=1), community(scenarios=3)

    for name, values in arrays(few, 0).items():
        np.testing.assert_array_equal(values, arrays(many, 0)[name], err_msg=name)


@pytest.mark.parametrize("minutes", [60, 30, 15])
@pytest.mark.parametrize("days", [1, 5])
def test_it_is_a_valid_bank_with_any_step_and_length(minutes: int, days: int) -> None:
    bank = community(days=days, step_minutes=minutes, homes=2)

    check_bank(bank)
    assert (bank.last_row - bank.first_row).tolist() == [days * 24 * 60 // minutes] * 2


def test_the_same_day_costs_the_same_energy_at_any_step() -> None:
    hours, quarters = community(days=20), community(days=20, step_minutes=15)

    assert quarters.series.pv_kw.mean() == pytest.approx(hours.series.pv_kw.mean(), rel=0.05)
    assert quarters.series.load_kw.mean() == pytest.approx(hours.series.load_kw.mean(), rel=0.05)


def test_every_session_can_be_served_and_ends_inside_the_scenario() -> None:
    bank = community(scenarios=8, days=7)
    devices = bank.devices

    assert (devices.reachable_kwh >= devices.target_kwh).all()
    for kind, sessions in ((CAR, 6), (APPLIANCE, 7)):  # the car stays overnight, so it does not come on the last day
        departures = devices.departs[..., kind].sum(1)
        assert (departures == sessions).all()
        assert not devices.departs[:, : bank.first_row[0], :, kind].any()
        assert not devices.plugged[:, bank.last_row[0] :, :, kind].any()


def test_tomorrow_has_other_prices_and_they_are_known_after_one() -> None:
    bank = community(days=3)
    price, announced = bank.series.buy[0].reshape(-1, 24), bank.series.announced_rows[0].reshape(-1, 24)

    assert (price[1] != price[2]).all()
    assert announced[1].tolist() == [*range(24, 11, -1), *range(35, 24, -1)]


def test_the_limits_and_prices_of_its_settings_are_those_of_the_bank() -> None:
    bank = community(home_import_kw=None, community_import_kw=9.0, peak_price=3.0, peak_floor_kw=1.0, wear_price=0.1, days=5)

    assert np.isinf(bank.series.home_import_kw).all()
    assert (bank.series.community_import_kw == 9.0).all()
    assert (bank.peak_price.tolist(), bank.peak_floor_kw.tolist()) == ([3.0, 3.0], [1.0, 1.0])
    assert (bank.batteries.wear_price == 0.1).all()
    assert bank.peak_share.tolist() == pytest.approx([5 / 30.4] * 2)


def test_a_community_that_would_fill_the_memory_is_refused_before_it_is_drawn() -> None:
    with pytest.raises(ValidationError, match="it would have 480,000,000 rows of homes, and 10,000,000 are the most"):
        community(scenarios=1_000_000, homes=4, days=3)


@pytest.mark.parametrize("wrong", [{"homes": 0}, {"days": -1}, {"step_minutes": 7}, {"wear_price": -0.1}])
def test_settings_that_make_no_sense_are_refused(wrong: dict[str, float]) -> None:
    with pytest.raises(ValidationError, match=next(iter(wrong))):
        community(**wrong)
