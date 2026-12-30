"""``graded``: the forecast ``issued``, but as wrong as somebody wants. It serves to see how much a better one is worth."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from energypilot.config import ConfigError, load_choice
from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Outlook
from energypilot.contracts.scenario import ScenarioBank
from tests.contracts.banks import still_bank, with_series
from tests.contracts.check_forecasts import check_forecast
from tests.contracts.compare import assert_same
from tests.contracts.pieces import community
from tests.forecasting.pieces import DAY, FIRST, check_it_reads_the_meters, dated, factory_of, forecaster

BANK = community(scenarios=24, days=3)
SERIES = ("load_kw", "pv_kw", "buy", "sell", "co2_kg")


def told(name: str, bank: ScenarioBank = BANK, horizon: int = 2 * DAY, **settings: Any) -> Outlook:
    """What a forecast says in one hour of every scenario. Together they go through the first two days."""
    everyone = np.arange(len(bank.ids))
    return forecaster(name, bank, **settings).outlook(everyone, bank.first_row + 2 * everyone % (2 * DAY), horizon)


@pytest.mark.parametrize(("error", "same_as"), [(0.0, "perfect"), (1.0, "issued")])
def test_its_two_ends_are_the_future_and_the_forecast(error: float, same_as: str) -> None:
    assert_same(told("graded", error=error), told(same_as), f"with {error} it is not {same_as}", atol=0)


def test_without_a_number_it_is_the_forecast() -> None:
    assert_same(told("graded"), told("issued"), "the usual error is not that of issued", atol=0)


@pytest.mark.parametrize("error", [0.5, 1.5, 2.0])
def test_in_between_and_beyond_it_is_as_many_times_wrong(error: float) -> None:
    graded, real, issued = told("graded", error=error), told("perfect"), told("issued")

    for name in SERIES:
        right, wrong, found = (getattr(one, name) for one in (real, issued, graded))
        expected = right + error * (wrong - right)
        possible = expected >= 0
        assert found[possible] == pytest.approx(expected[possible]), name
        assert (found[~possible] == 0).all(), name
    assert abs(issued.load_kw - real.load_kw).max() > 0.5, "with two equal forecasts, this says nothing"


def test_the_cars_to_come_fade_as_it_gets_worse() -> None:
    real, half, issued = told("perfect"), told("graded", error=0.5), told("graded", error=1.5)
    comes = np.isfinite(real.arrival_kwh)
    needs = (real.target_kwh - real.arrival_kwh)[comes]

    assert comes.sum() > 20
    assert (half.plugged == real.plugged).all()
    assert (half.departs == real.departs).all()
    assert (half.target_kwh - half.arrival_kwh)[comes] == pytest.approx(0.5 * needs)
    assert np.isnan(issued.arrival_kwh).all()
    assert (issued.plugged == told("issued").plugged).all()


def mixed(scenarios: int = 400) -> ScenarioBank:
    """Every other scenario has conditions that vary. In all of them, the forecast fails by a kW."""
    bank = with_series(still_bank(scenarios=scenarios, rows=2 * DAY), load_kw=5.0, pv_kw=5.0, pv_issued_kw=6.0)
    return replace(bank, groups=("randomized", "nominal") * (scenarios // 2))


def errors(bank: ScenarioBank) -> Floats:
    return told("graded", bank, horizon=6, error=[0.0, 2.0]).pv_kw[:, 0] - 5.0


def test_with_two_numbers_each_scenario_that_varies_has_its_own_error() -> None:
    found = errors(mixed())

    assert (found == found[:, :1]).all()  # the same number at every hour
    assert found[1::2] == pytest.approx(1.0)
    counts, _ = np.histogram(found[::2, 0], bins=5, range=(0, 2))
    assert counts.sum() == 200
    assert counts.min() > 25


def test_the_error_is_of_the_scenario_and_not_of_its_place_in_the_bank() -> None:
    bank = mixed(8)
    other = replace(bank, ids=("another", *bank.ids[:0:-1]), groups=("randomized",) * 8)

    here, there = errors(replace(bank, groups=("randomized",) * 8))[:, 0], errors(other)[:, 0]

    assert there[1:] == pytest.approx(here[:0:-1])
    assert there[0] != pytest.approx(here[0])


def test_what_it_says_is_possible_however_wrong_it_is() -> None:
    check_forecast(factory_of("graded", error=3.0), BANK)
    check_forecast(factory_of("graded", error=0.3), BANK)

    found = told("graded", error=8.0)
    for name in SERIES:
        assert (getattr(found, name) >= 0).all(), name
    assert (found.sell <= found.buy).all()


def test_a_price_below_zero_is_a_price() -> None:
    bank = with_series(dated(days=5), buy=-0.1, sell=-0.2)

    assert forecaster("graded", bank, error=2.0).outlook(FIRST, np.array([40]), DAY).buy == pytest.approx(-0.1)


def test_it_never_competes() -> None:
    assert not forecaster("graded", BANK, error=1.0).causal


def test_its_forecast_reads_what_the_meters_said(monkeypatch: pytest.MonkeyPatch) -> None:
    check_it_reads_the_meters("graded", monkeypatch, of="history", sun=False)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        ("-1", "should be greater than or equal to 0"),
        ("[2, 0]", "the first end of the interval is above the second"),
        ("[1]", r"\[1\]: Field required"),
    ],
)
def test_an_error_that_makes_no_sense_is_refused(tmp_path: Any, error: str, reason: str) -> None:
    file = tmp_path / "graded.yaml"
    file.write_text(f"name: graded\nsettings: {{ error: {error} }}\n")

    with pytest.raises(ConfigError, match=rf"settings.*{reason}"):
        load_choice(file, "energypilot.forecasting")
