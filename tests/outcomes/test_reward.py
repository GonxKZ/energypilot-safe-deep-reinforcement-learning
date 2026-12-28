"""A whole day resolved by hand, term by term, and what the reward must never count."""

from dataclasses import fields, is_dataclass, replace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.outcomes.reward import MoneyReward, RewardSettings
from energypilot.registry import Choice
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import still_bank, with_batteries, with_devices, with_series, with_session
from tests.contracts.doubles import NoForecast, Scripted

TERMS = ("energy", "carbon", "wear", "peak", "ramp", "service", "correction")


def play(bank: ScenarioBank, script: list[tuple[float, float]], copies: int = 1) -> StepRecord:
    """The day of a home whose battery and car are told exactly what to do, row by row."""
    layer = Choice(name="boxes").make("energypilot.safety")
    everyone = np.arange(copies) % len(bank.ids)
    return run_episodes(BatchSimulator(bank, NoForecast(), copies), Scripted(script), layer, scenarios=everyone)


def a_day() -> ScenarioBank:
    """Four rows of six hours. In the second one, selling costs money, and buying pays."""
    bank = still_bank(rows=4, step_hours=6.0)
    before = [0.0] * 4
    bank = with_series(
        bank,
        load_kw=np.array([*before, 2.0, 0.5, 3.0, 3.0, *before])[:, None],
        pv_kw=np.array([*before, 0.0, 4.0, 0.0, 0.0, *before])[:, None],
        buy=np.array([*before, 0.10, -0.02, 0.50, 0.20, *before]),
        sell=np.array([*before, 0.05, -0.06, 0.05, 0.05, *before]),
        co2_kg=0.2,
    )
    bank = with_batteries(bank, capacity_kwh=np.array([[20.0]]), start_kwh=np.array([[10.0]]), wear_price=np.array([[0.06]]))
    bank = replace(bank, peak_price=np.array([4.0]), peak_floor_kw=np.array([2.5]), peak_share=np.array([0.5]))
    return with_session(bank, first=6, rows=2, arrival=10.0, target=30.0)


# Battery and car. In the third row only 14.49 of the 30 kWh asked from the battery are left above its reserve: 2.415 kW.
SCRIPT = [(1.0, 0.0), (0.5, 0.0), (-5.0, 2.0), (0.0, 1.5)]
METER = [2 + 1, 0.5 - 4 + 0.5, 3 - 2.415 + 2, 3 + 1.5]


def test_a_day_by_hand() -> None:
    bank = a_day()
    trace = play(bank, SCRIPT)
    assert trace.flows.net_kw[:, 0, 0].tolist() == pytest.approx(METER)

    terms = MoneyReward(RewardSettings(carbon_price=0.1, ramp_price=0.01)).terms(trace, bank)

    expected = {
        # Six hours of what the home would have paid without moving anything, less what it paid.
        "energy": [6 * (0.10 * 2 - 0.10 * 3), 6 * (0.06 * 3.5 - 0.06 * 3.0), 6 * 0.50 * (3 - 2.585), 6 * 0.20 * (3 - 4.5)],
        "wear": [-0.06 * 6 * 1, -0.06 * 6 * 0.5, -0.06 * 6 * 2.415, 0.0],
        # Half a month at 4 for each kW above 2.5. The third row stays below the peak of the first.
        "peak": [-2 * 0.5, 0.0, 0.0, -2 * 1.5],
        # The car leaves with 10 + 9.6 + 7.2 of the 30 kWh it asked for.
        "service": [0.0, 0.0, 0.0, -5 * 3.2],
        "correction": [0.0, 0.0, -0.1 * ((5 - 2.415) / 5) ** 2, 0.0],
        "carbon": [-0.1 * 0.2 * 6 * 1, 0.0, 0.1 * 0.2 * 6 * 0.415, -0.1 * 0.2 * 6 * 1.5],
        "ramp": [-0.01 * 6 * 3, -0.01 * 6 * 6, -0.01 * 6 * 5.585, -0.01 * 6 * 1.915],
    }
    for name, values in expected.items():
        assert getattr(terms, name)[:, 0, 0].tolist() == pytest.approx(values, abs=1e-12), name
    assert terms.total().sum() == pytest.approx(sum(sum(values) for values in expected.values()))


def test_the_rises_add_up_to_the_price_of_the_peak() -> None:
    trace = play(a_day(), SCRIPT)

    peak = MoneyReward().terms(trace, a_day()).peak

    assert peak.sum() == pytest.approx(-4.0 * 0.5 * (4.5 - 2.5))


def test_carbon_and_ramp_cost_nothing_unless_they_are_given_a_price() -> None:
    terms = MoneyReward().terms(play(a_day(), SCRIPT), a_day())

    assert not terms.carbon.any()
    assert not terms.ramp.any()


def test_the_prices_of_peak_and_wear_are_those_of_the_bank() -> None:
    bank = a_day()
    free = with_batteries(replace(bank, peak_price=np.zeros(1)), wear_price=np.zeros((1, 1)))
    trace = play(bank, SCRIPT)

    terms = MoneyReward().terms(trace, free)

    assert not terms.peak.any()
    assert not terms.wear.any()
    np.testing.assert_array_equal(terms.energy, MoneyReward().terms(trace, bank).energy)


def test_with_a_negative_price_charging_is_paid() -> None:
    bank = with_series(still_bank(rows=1), buy=-0.3, sell=-0.3)

    assert MoneyReward().terms(play(bank, [(2.0, 0.0)]), bank).energy.item() == pytest.approx(0.6)


def test_what_a_car_gives_back_wears_its_battery_and_what_it_takes_does_not() -> None:
    bank = with_devices(still_bank(rows=2), export_kw=np.array([[[3.0, 0.0]]]))
    bank = with_batteries(with_session(bank, first=24, rows=2, arrival=20.0, target=0.0), wear_price=np.array([[0.1]]))

    wear = MoneyReward().terms(play(bank, [(0.0, -3.0), (0.0, 5.0)]), bank).wear

    assert wear[:, 0, 0].tolist() == pytest.approx([-0.3, 0.0])


def test_doing_what_was_asked_costs_no_correction() -> None:
    bank = with_session(still_bank(rows=3), first=24, rows=3, arrival=20.0, target=30.0)

    correction = MoneyReward().terms(play(bank, [(2.0, 3.0), (-1.0, 7.0), (0.3, 1.4)]), bank).correction

    assert np.abs(correction).max() < 1e-20


def test_a_home_without_battery_has_nothing_to_correct() -> None:
    bank = with_batteries(
        still_bank(rows=1), capacity_kwh=np.zeros((1, 1)), power_kw=np.zeros((1, 1)), start_kwh=np.zeros((1, 1))
    )

    assert MoneyReward().terms(play(bank, [(4.0, 0.0)]), bank).correction.item() == 0.0


def test_a_cut_costs_the_demand_that_was_left_without_supply_and_nothing_else() -> None:
    bank = with_series(still_bank(rows=1), load_kw=2.0, grid_up=np.arange(49)[:, None] != 24)

    terms = MoneyReward().terms(play(bank, [(-0.5, 0.0)]), bank)

    assert terms.service.item() == pytest.approx(-5 * 1.5)
    assert terms.energy.item() == 0.0  # standing still would not have bought anything either


def test_what_was_out_of_reach_since_the_arrival_is_nobody_s_fault() -> None:
    bank = with_session(still_bank(rows=1), first=24, rows=1, arrival=10.0, target=38.0)

    trace = play(bank, [(0.0, 7.0)])

    assert trace.flows.impossible_kwh.sum() == pytest.approx(38 - 10 - 7 * 0.8)
    assert MoneyReward().terms(trace, bank).service.item() == pytest.approx(0.0)


def test_nothing_is_paid_after_the_end_of_a_scenario() -> None:
    bank = with_series(still_bank(scenarios=2, rows=4), load_kw=np.arange(52.0)[:, None], co2_kg=0.5)
    bank = replace(with_batteries(bank, wear_price=np.full((2, 1), 0.1)), last_row=np.array([26, 28]), peak_price=np.ones(2))

    terms = MoneyReward(RewardSettings(carbon_price=1.0, ramp_price=1.0)).terms(play(bank, [(1.0, 0.0)] * 4, copies=2), bank)

    for name in ("energy", "carbon", "wear", "peak", "ramp"):
        values: Floats = getattr(terms, name)[..., 0]
        assert not values[2:, 0].any(), name
        assert values[2:, 1].all(), name


@pytest.mark.parametrize("name", TERMS)
def test_a_trace_is_worth_the_same_whole_or_row_by_row(name: str) -> None:
    trace, bank = play(a_day(), SCRIPT), a_day()
    reward = MoneyReward(RewardSettings(carbon_price=0.1, ramp_price=0.01))

    def row(record: Any, t: int) -> Any:
        if is_dataclass(record) and not isinstance(record, type):
            return type(record)(**{f.name: row(getattr(record, f.name), t) for f in fields(record)})
        return record[t] if isinstance(record, np.ndarray) else record

    whole: Floats = getattr(reward.terms(trace, bank), name)

    assert whole.shape == (4, 1, 1)
    for t in range(4):
        np.testing.assert_array_equal(getattr(reward.terms(row(trace, t), bank), name), whole[t])


@pytest.mark.parametrize("name", ["service_price", "correction_weight", "carbon_price", "ramp_price"])
def test_a_price_cannot_be_a_prize(name: str) -> None:
    with pytest.raises(ValidationError, match=name):
        RewardSettings.model_validate({name: -1.0})
