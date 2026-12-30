"""Who decides, row by row: the control while it can be trusted, and the fallback in the rest."""

from math import inf, nan
from typing import Any

import numpy as np
import pytest

from energypilot.contracts.scenario import ScenarioBank
from energypilot.outcomes.budgets import Budgets
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import still_bank, with_series
from tests.contracts.check_layers import check_layer
from tests.contracts.doubles import Scripted
from tests.contracts.pieces import simulate
from tests.safety.guarded import SPARE_KW, Asks, guarded, in_rows, shield


def test_with_every_signal_on_it_also_fulfils_the_contract_of_a_layer() -> None:
    """The budgets are so small that the fallback is often in command, and the memory of each copy matters."""
    budgets = Budgets(service_kwh=1.0, request_kwh=1.0)

    check_layer(shield(deadline=True, budgets=budgets, usual_interventions=0.1, most_decision_ms=1e6))


def test_a_control_that_can_be_trusted_decides() -> None:
    done = guarded(still_bank(rows=3), Asks(in_rows(0, 2, power=0.5)), shield())

    assert done.flows.unit_kw[:, 0, 0, 0].tolist() == [0.5, 0.0, 0.5]
    assert not done.ruling.replaced.any()


@pytest.mark.parametrize("strange", [nan, inf, -inf])
def test_the_fallback_decides_while_the_order_is_not_finite(strange: float) -> None:
    done = guarded(still_bank(rows=4), Asks(in_rows(1, 2, power=strange, otherwise=0.5)), shield())

    assert done.flows.unit_kw[:, 0, 0, 0].tolist() == [0.5, SPARE_KW, SPARE_KW, 0.5]
    assert done.ruling.replaced[:, 0].tolist() == [False, True, True, False]


def test_the_fallback_decides_while_the_control_does_not_trust_what_it_sees() -> None:
    done = guarded(still_bank(rows=4), Asks(lambda _: 0.5, trusted=lambda row: ~np.isin(row, [0, 2])), shield())

    assert done.flows.unit_kw[:, 0, 0, 0].tolist() == [SPARE_KW, 0.5, SPARE_KW, 0.5]


def narrow(import_kw: float, *, rows: int = 1) -> ScenarioBank:
    return with_series(still_bank(rows=rows), home_import_kw=import_kw)


@pytest.mark.parametrize(
    ("asked", "power", "distance"),
    [
        pytest.param(3.0, 1.0, 2.0, id="two kilowatts away, it is corrected"),
        pytest.param(3.1, SPARE_KW, 2.85, id="farther, it is replaced"),
    ],
)
def test_a_request_too_far_from_what_fits_is_replaced(asked: float, power: float, distance: float) -> None:
    done = guarded(narrow(1.0), Asks(lambda _: asked), shield(most_distance_kw=2.0))

    assert done.flows.unit_kw[0, 0, 0, 0] == pytest.approx(power)
    assert done.ruling.distance_kw.item() == pytest.approx(distance)  # always from what the control asked for


def test_the_distance_is_that_of_the_whole_community() -> None:
    """Three homes that lack 1.2 kW each are 2.08 kW away together."""
    bank = with_series(still_bank(homes=3, rows=1), home_import_kw=1.0)

    done = guarded(bank, Asks(lambda _: 2.2), shield(most_distance_kw=2.0))

    assert done.ruling.replaced.item()


def test_the_control_is_back_as_soon_as_it_asks_for_what_fits() -> None:
    done = guarded(narrow(1.0, rows=3), Asks(in_rows(1, power=4.0, otherwise=0.5)), shield())

    assert done.ruling.replaced[:, 0].tolist() == [False, True, False]


def test_what_the_fallback_asks_for_is_filtered_too() -> None:
    done = guarded(narrow(1.0), Asks(lambda _: nan), shield(), fallback=Scripted([(4.0, 0.0)]))

    assert done.ruling.replaced.item()
    assert done.flows.unit_kw[0, 0, 0, 0] == pytest.approx(1.0)
    assert done.ruling.residual_kw.item() == 0.0


def test_only_the_copies_with_a_reason_change_hands() -> None:
    doubts = Asks(lambda _: 0.5, trusted=lambda row: np.arange(row.size) != 1)

    done = guarded(still_bank(scenarios=3, rows=1), doubts, shield())

    assert done.flows.unit_kw[0, :, 0, 0].tolist() == [0.5, SPARE_KW, 0.5]


def test_without_a_fallback_it_only_filters() -> None:
    done: Any = run_episodes(simulate(narrow(1.0)), Asks(lambda _: 4.0, trusted=lambda _: False), shield())

    assert not done.ruling.replaced.any()
    assert done.flows.unit_kw[0, 0, 0, 0] == pytest.approx(1.0)
