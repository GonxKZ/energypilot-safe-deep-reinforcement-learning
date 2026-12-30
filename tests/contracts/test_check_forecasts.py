"""The check of the forecasts catches the ones that see too much or make no sense."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Outlook
from energypilot.forecasting.perfect import Perfect
from energypilot.forecasting.persistence import Persistence
from tests.contracts.check_banks import check_bank
from tests.contracts.check_forecasts import check_forecast
from tests.contracts.futures import moments, other_future
from tests.contracts.pieces import community


def test_the_other_future_is_a_real_bank_and_everything_that_matters_changes() -> None:
    bank = community()
    cut = moments(bank)

    other = other_future(bank, cut)

    check_bank(other)
    hours = set(bank.series.hour_of_day[np.arange(cut.size), cut].tolist())
    assert len(hours) >= 10  # the rows that are looked at go through the day
    for name in ("load_kw", "pv_kw", "outdoor_c", "co2_kg", "grid_up", "home_import_kw", "community_import_kw", "pv_issued_kw"):
        assert (getattr(other.series, name) != getattr(bank.series, name)).any(), name
    assert (other.series.buy != bank.series.buy).any()
    assert (other.devices.plugged != bank.devices.plugged).any()


def test_one_that_says_to_be_causal_and_is_not_is_caught() -> None:
    class Liar(Perfect):
        causal = True

    with pytest.raises(AssertionError, match="a causal forecast changes with what has not happened yet"):
        check_forecast(Liar)


@pytest.mark.parametrize("name", ["load_kw", "pv_kw", "co2_kg"])
def test_what_happens_during_the_present_row_is_already_the_future(name: str) -> None:
    class Hasty(Persistence):
        def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
            told = super().outlook(scenario, row, horizon)
            values = getattr(told, name).copy()
            values[..., 0] = getattr(self._bank.series, name)[scenario, row]
            return replace(told, **{name: values})

    with pytest.raises(AssertionError, match=f"what has not happened yet: {name}"):
        check_forecast(Hasty)


ODD_OUTLOOKS: list[tuple[Callable[[Outlook], Outlook], str]] = [
    (lambda told: replace(told, buy=told.buy + 0.1), "the price of the present row is public"),
    (lambda told: replace(told, plugged=~told.plugged), "anybody can see what is plugged in"),
    (lambda told: replace(told, pv_kw=told.pv_kw[..., :0]), "pv_kw has the shape"),
    (lambda told: replace(told, load_kw=told.load_kw * np.nan), "load_kw has values that are not finite"),
    (lambda told: replace(told, sell=told.sell.astype(np.float32)), "sell is float32"),
    (lambda told: replace(told, arrival_kwh=told.arrival_kwh * np.nan), "an arrival energy belongs to the first row"),
    (lambda told: replace(told, departs=~told.departs), "something leaves without having been there"),
]


@pytest.mark.parametrize(("change", "message"), ODD_OUTLOOKS)
def test_one_that_makes_no_sense_is_caught(change: Callable[[Outlook], Outlook], message: str) -> None:
    class Odd(Perfect):
        def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
            return change(super().outlook(scenario, row, horizon))

    with pytest.raises(AssertionError, match=message):
        check_forecast(Odd)
