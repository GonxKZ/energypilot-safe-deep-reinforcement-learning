"""The check of the banks catches each thing that the rest of the package takes for granted."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from energypilot.contracts.scenario import ScenarioBank
from tests.contracts.check_banks import check_bank
from tests.contracts.pieces import community


def series(name: str, change: Callable[[Any], Any]) -> Callable[[ScenarioBank], ScenarioBank]:
    return lambda bank: replace(bank, series=replace(bank.series, **{name: change(getattr(bank.series, name))}))


def devices(name: str, change: Callable[[Any], Any]) -> Callable[[ScenarioBank], ScenarioBank]:
    return lambda bank: replace(bank, devices=replace(bank.devices, **{name: change(getattr(bank.devices, name))}))


WRONG: list[tuple[Callable[[ScenarioBank], ScenarioBank], str]] = [
    (lambda bank: replace(bank, ids=("a",) * len(bank.ids)), "two scenarios have the same name"),
    (lambda bank: replace(bank, fingerprint="nobody knows"), "the fingerprint is not a SHA-256"),
    (lambda bank: replace(bank, first_row=bank.first_row - 1), "a forecast needs 24 hours of history"),
    (lambda bank: replace(bank, last_row=bank.last_row + 1), "a plan needs 24 hours of prices"),
    (lambda bank: replace(bank, peak_share=bank.peak_share * 0), "a billing period pays between nothing and the whole"),
    (series("load_kw", lambda load: load.astype(np.float32)), "load_kw is float32"),
    (series("pv_kw", lambda pv: pv[..., 0]), "pv_kw has the shape"),
    (series("load_kw", lambda load: -load), "load_kw has negative values"),
    (series("buy", lambda buy: buy * np.nan), "buy has values that are not finite"),
    (series("sell", lambda sell: sell + 1), "a kWh cannot be sold for more than it costs"),
    (series("hour_of_day", lambda hour: hour * 0), "the hours do not follow one another"),
    (series("announced_rows", lambda rows: rows * 0), "the price of the present row is always known"),
    (series("period_rows_left", lambda rows: rows * 0 + 5), "do not count down to 1"),
    (devices("departs", lambda departs: departs & False), "a session ends without a departure"),
    (devices("departs", lambda departs: departs | True), "something leaves without having been there"),
    (devices("arrival_kwh", lambda arrival: arrival * np.nan), "with how much energy the device comes"),
    (devices("arrival_kwh", np.nan_to_num), "outside the first row of a session"),
    (devices("target_kwh", lambda target: 99 * target), "a device wants more than it can hold"),
    (devices("declared_rows", lambda rows: rows * 2), "the declared stay does not count down"),
    (devices("reachable_kwh", lambda reachable: reachable * 0), "less than what the device brings"),
]


@pytest.mark.parametrize(("change", "message"), WRONG)
def test_a_bank_with_one_thing_wrong_is_caught(change: Callable[[ScenarioBank], ScenarioBank], message: str) -> None:
    with pytest.raises(AssertionError, match=message):
        check_bank(change(community()))


def test_only_a_bank_of_the_test_split_may_come_without_prices() -> None:
    bank = community()
    nothing = np.full_like(bank.series.buy, np.nan)
    sealed = replace(
        bank, split="test", series=replace(bank.series, buy=nothing, sell=nothing), peak_price=bank.peak_price * np.nan
    )

    check_bank(sealed)
    with pytest.raises(AssertionError, match="buy has values that are not finite"):
        check_bank(replace(sealed, split="validation"))
