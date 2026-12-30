"""What each budget counts, home by home, and what it must leave out."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue, ValidationError

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Controller
from energypilot.contracts.safety import SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.outcomes.budgets import Budgets, ServiceBudgets
from energypilot.registry import Choice
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import CAR, still_bank, with_series, with_session
from tests.contracts.doubles import NoForecast, Scripted

SERVICE, REQUEST = 0, 1


def costs(bank: ScenarioBank, *script: tuple[float, float]) -> Floats:
    """Use of both budgets, [T, B, 2], when every home asks for the same power of battery and car."""
    layer = Choice(name="boxes").make("energypilot.safety")
    return ServiceBudgets().costs(run_episodes(BatchSimulator(bank, NoForecast(), 1), Scripted(list(script)), layer))[:, 0]


def homes(*load_kw: float, home_kw: float = np.inf, community_kw: float = np.inf, step_hours: float = 1.0) -> ScenarioBank:
    bank = still_bank(homes=len(load_kw), rows=1, step_hours=step_hours)
    return with_series(bank, load_kw=np.array(load_kw), home_import_kw=home_kw, community_import_kw=community_kw)


def test_the_budgets_have_the_names_of_the_configuration() -> None:
    assert ServiceBudgets().names == tuple(Budgets.model_fields) == ("service_kwh", "request_kwh")


def test_asking_for_less_than_the_limits_uses_nothing() -> None:
    assert not costs(homes(1.0, 2.0, home_kw=5.75, community_kw=14.0), (3.0, 0.0)).any()


def test_each_home_answers_for_what_it_asks_above_its_own_limit() -> None:
    used = costs(homes(1.0, 4.0, home_kw=5.75, step_hours=0.5), (3.0, 0.0))

    assert used[0, :, REQUEST].tolist() == [0.0, pytest.approx(0.5 * 1.25)]


def test_the_excess_that_only_appears_in_the_sum_is_shared_in_equal_parts() -> None:
    used = costs(homes(1.0, 2.0, 0.0, community_kw=6.0), (3.0, 0.0))

    assert used[0, :, REQUEST].tolist() == pytest.approx([2.0] * 3)  # 12 kW asked for and room for 6


def test_an_excess_is_not_counted_twice() -> None:
    used = costs(homes(1.0, 4.0, home_kw=5.0, community_kw=8.0), (3.0, 0.0))

    # The second home asks for 2 kW over its limit. Without them the community asks for 9, one more than it can.
    assert used[0, :, REQUEST].tolist() == pytest.approx([0.5, 2.5])


def test_what_the_demand_exceeds_alone_is_nobody_s_fault() -> None:
    still = costs(homes(7.0, 9.0, home_kw=5.75, community_kw=14.0), (0.0, 0.0))
    helping = costs(homes(7.0, 9.0, home_kw=5.75, community_kw=14.0), (-1.0, 0.0))
    charging = costs(homes(7.0, 9.0, home_kw=5.75, community_kw=14.0), (1.0, 0.0))

    assert not still.any()
    assert not helping.any()
    assert charging[0, :, REQUEST].tolist() == pytest.approx([1.0, 1.0])


def test_a_charge_on_purpose_counts_even_if_the_equipment_could_not_do_it() -> None:
    full = homes(3.0, home_kw=5.0)
    full.batteries.start_kwh[:] = 10.0

    assert costs(full, (4.0, 0.0))[0, 0, REQUEST] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("name", "settings"),
    [("idle", {}), ("self-consumption", {"charge": "even"}), ("self-consumption", {"charge": "flat-out"})],
)
def test_a_rule_that_asks_for_nothing_impossible_uses_what_its_meters_read(name: str, settings: dict[str, JsonValue]) -> None:
    """A battery that offered the energy it has not would hide what the cars ask for above the limits."""
    bank: ScenarioBank = Choice(name="synthetic", settings={"scenarios": 4, "days": 7}).make("energypilot.scenarios")
    rule: Controller = Choice(name=name, settings=settings).make("energypilot.controllers")
    layer: SafetyLayer = Choice(name="boxes").make("energypilot.safety")

    trace = run_episodes(BatchSimulator(bank, NoForecast(), 4), rule, layer)
    asked = ServiceBudgets().costs(trace)[..., REQUEST]
    read = ServiceBudgets().costs(replace(trace, requested_kw=trace.flows.unit_kw))[..., REQUEST]

    assert not trace.ruling.distance_kw.any()
    assert asked.sum() > 0
    np.testing.assert_allclose(asked, read, atol=1e-9)


def test_service_counts_what_is_missing_when_the_car_leaves() -> None:
    bank = with_session(still_bank(rows=2), first=24, rows=2, arrival=20.0, target=30.0)

    assert costs(bank, (0.0, 5.0), (0.0, 5.0))[:, 0, SERVICE].tolist() == [0.0, pytest.approx(2.0)]


def test_service_does_not_count_what_nobody_could_have_given() -> None:
    bank = with_session(still_bank(rows=1), first=24, rows=1, arrival=20.0, target=35.0)

    assert costs(bank, (0.0, 7.0))[0, 0, SERVICE] == pytest.approx(0.0)
    assert costs(bank, (0.0, 0.0))[0, 0, SERVICE] == pytest.approx(5.6)


def test_service_also_counts_the_demand_of_a_power_cut() -> None:
    bank = with_series(still_bank(rows=1), load_kw=2.0, grid_up=np.arange(49)[:, None] != 24)

    assert costs(bank, (-0.5, 0.0))[0, 0, SERVICE] == pytest.approx(1.5)


def test_a_finished_scenario_uses_nothing_more() -> None:
    bank = with_series(still_bank(scenarios=2, rows=4), home_import_kw=1.0)
    bank.last_row[0] = 26
    layer = Choice(name="boxes").make("energypilot.safety")

    used = ServiceBudgets().costs(run_episodes(BatchSimulator(bank, NoForecast(), 2), Scripted([(3.0, 0.0)] * 4), layer))

    assert used[:, 0, 0, REQUEST].tolist() == [2.0, 2.0, 0.0, 0.0]
    assert used[:, 1, 0, REQUEST].tolist() == [2.0] * 4


@given(
    demand=st.lists(st.floats(-6, 9), min_size=2, max_size=4),
    asked=st.lists(st.tuples(st.floats(-6, 6), st.floats(-1, 8)), min_size=3, max_size=3),
    home_kw=st.floats(0, 9),
    community_kw=st.floats(0, 20),
)
def test_no_budget_is_ever_given_back(
    demand: list[float], asked: list[tuple[float, float]], home_kw: float, community_kw: float
) -> None:
    bank = still_bank(homes=len(demand), rows=3)
    bank = with_series(
        bank,
        load_kw=np.maximum(demand, 0.0),
        pv_kw=np.maximum(np.negative(demand), 0.0),
        home_import_kw=home_kw,
        community_import_kw=community_kw,
    )
    for home, (first, last) in enumerate(pairwise([24, 25, 27])):
        bank = with_session(bank, where=(0, home, CAR), first=first, rows=last - first, arrival=5.0, target=15.0)

    used = costs(bank, *asked)

    assert np.isfinite(used).all()
    assert (used >= 0).all()


@pytest.mark.parametrize("wrong", [{"service_kwh": -1.0, "request_kwh": 1.0}, {"service_kwh": 1.0}])
def test_both_budgets_are_needed_and_none_is_negative(wrong: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        Budgets.model_validate(wrong)
