"""The projection in its place, between a control and the equipment."""

from math import inf, nan

import numpy as np
import pytest

from energypilot.contracts.control import Controller
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.registry import Choice
from energypilot.safety.projection import Projection, ProjectionSettings, distance_kw
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import still_bank, with_series, with_session
from tests.contracts.check_layers import Swing, Wild, check_layer, narrow_community
from tests.contracts.doubles import Scripted
from tests.contracts.pieces import rule, simulate


def layer(*, deadline: bool = False) -> Projection:
    return Projection(ProjectionSettings(deadline=deadline))


def test_with_deadlines_it_also_fulfils_the_contract_of_a_layer() -> None:
    check_layer(layer(deadline=True))


@pytest.mark.parametrize("deadline", [False, True])
@pytest.mark.parametrize("control", [Swing(), Wild(), rule("self-consumption")], ids=lambda control: control.name)
def test_everything_that_leaves_the_filter_flows(control: Controller, deadline: bool) -> None:
    done = run_episodes(simulate(narrow_community()), control, layer(deadline=deadline))

    live = done.flows.live
    np.testing.assert_allclose(done.flows.unit_kw[live], done.ruling.power_kw[live], rtol=0, atol=1e-6)


def test_no_connection_exceeds_its_limit_unless_it_is_told() -> None:
    bank = narrow_community()
    done, bare = (
        run_episodes(simulate(bank), Swing(), Choice(name=name).make("energypilot.safety")) for name in ("projection", "boxes")
    )

    def exceeds(trace: StepRecord) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]]:
        f = trace.flows
        return (f.net_kw > f.home_import_kw + 1e-6).any(-1) | (f.net_kw.sum(-1) > f.community_import_kw + 1e-6)

    assert exceeds(bare).mean() > 0.3
    assert not (exceeds(done) & (done.ruling.residual_kw == 0)).any()
    assert (done.ruling.residual_kw > 0).mean() < 0.05


@pytest.mark.parametrize(("asked", "distance"), [(3.0, 2.0), (nan, 1.0), (inf, inf), (-inf, inf), (1e300, inf)])
def test_the_distance_to_a_strange_request(asked: float, distance: float) -> None:
    """What is not a number asked for nothing, and it is done one kilowatt."""
    assert distance_kw(np.array([[[1.0, 0.0]]]), np.array([[[asked, 0.0]]])).tolist() == [distance]


def night(*, home_import_kw: float = inf) -> ScenarioBank:
    """A car that needs three hours at its 7 kW and stays for four, in a home whose battery can give 3.6 kWh."""
    bank = with_session(still_bank(rows=4), first=24, rows=4, arrival=10.0, target=26.8)
    return with_series(bank, home_import_kw=home_import_kw)


def lazy() -> Scripted:
    """A control that never charges anything."""
    return Scripted([(0.0, 0.0)] * 4)


def test_with_deadlines_a_car_is_ready_even_if_nobody_charges_it() -> None:
    done, without = (run_episodes(simulate(night()), lazy(), layer(deadline=chosen)) for chosen in (True, False))

    assert done.flows.unit_kw[:, 0, 0, 1].tolist() == pytest.approx([0.0, 7.0, 7.0, 7.0])
    assert done.flows.missing_kwh.sum() == pytest.approx(0.0, abs=1e-9)
    assert without.flows.missing_kwh.sum() == pytest.approx(16.8)


def test_a_deadline_that_does_not_fit_is_counted_in_every_row() -> None:
    """With 5 kW, the battery helps for an hour with 2 kW and for another with the 1.6 that it has left."""
    filtered = layer(deadline=True)

    done = run_episodes(simulate(night(home_import_kw=5.0)), lazy(), filtered)

    assert done.flows.unit_kw[:, 0, 0].T.tolist() == [
        pytest.approx([0.0, -2.0, -1.6, 0.0]),
        pytest.approx([0, 7, 6.6, 5]),
        [0] * 4,
    ]
    assert [(alarm.signal, alarm.effect, alarm.copy, alarm.row) for alarm in filtered.alarms] == [
        ("deadline", "count", 0, 26),
        ("deadline", "count", 0, 27),
    ]
    assert [alarm.value for alarm in filtered.alarms] == pytest.approx([0.4, 2.0])
    assert (done.ruling.residual_kw == 0.0).all()


def test_one_that_fits_is_not() -> None:
    filtered = layer(deadline=True)

    run_episodes(simulate(night()), lazy(), filtered)

    assert filtered.alarms == ()


def test_nobody_counts_the_deadlines_without_asking() -> None:
    filtered = layer()

    run_episodes(simulate(night(home_import_kw=5.0)), lazy(), filtered)

    assert filtered.alarms == ()


def test_a_layer_that_is_used_again_forgets_the_copies_that_are_no_longer_there() -> None:
    filtered, bank = layer(deadline=True), night(home_import_kw=5.0)
    run_episodes(simulate(bank, copies=2), lazy(), filtered, scenarios=np.array([0, 0]))
    assert {alarm.copy for alarm in filtered.alarms} == {0, 1}

    run_episodes(simulate(bank), lazy(), filtered)

    assert [(alarm.copy, alarm.row) for alarm in filtered.alarms] == [(0, 26), (0, 27)]
