"""What the tests of the forecasts share."""

import importlib
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from energypilot.contracts.control import Forecaster, ForecasterFactory
from energypilot.contracts.scenario import ScenarioBank
from energypilot.registry import Choice
from tests.contracts.banks import still_bank, with_series
from tests.contracts.check_forecasts import check_forecast
from tests.contracts.compare import assert_same
from tests.contracts.pieces import community

FIRST, DAY = np.array([0]), 24


def factory_of(name: str, **settings: Any) -> ForecasterFactory:
    factory: ForecasterFactory = Choice(name=name, settings=settings).make("energypilot.forecasting")
    return factory


def forecaster(name: str, bank: ScenarioBank, **settings: Any) -> Forecaster:
    return factory_of(name, **settings)(bank)


def dated(days: int) -> ScenarioBank:
    """The demand of an hour is its day times a hundred and its hour. The sun is ten thousand more, and the CO2, twenty."""
    day, hour = np.divmod(np.arange((days + 2) * DAY), DAY)
    number = 100.0 * day + hour
    bank = with_series(still_bank(rows=days * DAY), load_kw=number[:, None], pv_kw=number[:, None] + 1e4, co2_kg=number + 2e4)
    return with_series(bank, buy=number + 3e4, sell=number)


def check_it_is_causal(name: str) -> None:
    """At any hour, also with quarters of an hour, two days ahead and several days of history."""
    factory = factory_of(name)
    assert factory(community()).causal
    check_forecast(factory, community(scenarios=24, days=9))
    check_forecast(factory, community(scenarios=24, days=3, step_minutes=15))


def check_it_reads_the_meters(name: str, monkeypatch: pytest.MonkeyPatch, *, of: str | None = None, sun: bool = True) -> None:
    """What it knows of the past comes from ``seen``, which is where the faults of the meters will be. Nothing else changes."""
    bank = community(scenarios=3, days=3)
    everyone, row = np.arange(3), bank.first_row + 30
    module = importlib.import_module(f"energypilot.forecasting.{of or name}")
    measured = module.seen

    def broken(asked: ScenarioBank) -> Any:
        load, pv = measured(asked)
        return load + 1000, pv + 2000

    before = forecaster(name, bank).outlook(everyone, row, DAY)
    monkeypatch.setattr(module, "seen", broken)
    after = forecaster(name, bank).outlook(everyone, row, DAY)

    assert after.load_kw == pytest.approx(before.load_kw + 1000)
    assert after.pv_kw == pytest.approx(before.pv_kw + 2000 * sun)
    assert_same(replace(after, load_kw=before.load_kw, pv_kw=before.pv_kw), before, "something else changes", atol=0)
