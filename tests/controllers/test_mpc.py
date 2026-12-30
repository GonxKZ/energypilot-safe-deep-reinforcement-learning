"""The predictive control: what it asks for in cases worked out by hand, and what it does when something goes wrong."""

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Forecaster, Order, Outlook, View
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Start, StepRecord
from energypilot.controllers._program import EARLY, Program, Solution, Window
from energypilot.controllers.mpc import Mpc, MpcSettings, plant_of, window_of
from energypilot.outcomes.bill import bill
from energypilot.outcomes.budgets import ServiceBudgets
from energypilot.registry import Choice
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import CAR, still_bank, with_batteries, with_devices, with_series, with_session
from tests.contracts.pieces import boxes, community, rule, simulate

NOW = 24  # the first row that is decided
CHEAP, DEAR = 0.20, 0.50


def mpc(**settings: Any) -> Mpc:
    control: Mpc = Choice(name="mpc", settings=settings).make("energypilot.controllers")
    return control


def view_of(bank: ScenarioBank, **start: Any) -> View:
    simulator = simulate(bank, forecaster="perfect")
    everyone = np.arange(len(bank.ids))
    simulator.place(everyone, Start(scenario=everyone, **start))
    return simulator.view()


def plan_of(view: View, **settings: Any) -> tuple[Window, Solution]:
    """The first plan of the first community, whole."""
    chosen = MpcSettings.model_validate_json(json.dumps(settings))
    ahead = view.outlook(chosen.horizon_hours)
    window = window_of(view, ahead, 0, chosen)
    rows = ahead.buy.shape[1]
    program = Program(
        plant_of(view, 0, chosen),
        rows=rows,
        periods=2,
        missing_price=chosen.missing_price,
        excess_price=chosen.excess_price,
    )
    found = program.solve(window)
    assert found is not None
    return window, found


def day(*prices: tuple[int, float], **series: Any) -> ScenarioBank:
    """Three days in which a kWh costs 0.20, except from each of the given rows on. The first one is now."""
    buy = np.full(72, CHEAP)
    for since, price in prices:
        buy[NOW + since :] = price
    return with_series(still_bank(), buy=buy, **series)


def order(bank: ScenarioBank, **settings: Any) -> Order:
    return mpc(**settings).act(view_of(bank))


# --- What it asks for


def test_what_it_keeps_on_purpose_is_a_floor_and_the_rest_follows_the_meter() -> None:
    wait, spend = day((3, DEAR), (8, CHEAP), load_kw=1.0), day((0, DEAR), (5, CHEAP), load_kw=1.0)

    kept, spent = order(wait), order(spend)

    # Five dear hours need 5 kWh and there are 4 above the reserve, which give 3.6. So it stores more while it is cheap.
    assert kept.battery_low_kw.item() > 0
    assert kept.battery_high_kw.item() == 5.0
    assert (spent.battery_low_kw.item(), spent.battery_high_kw.item()) == (-5.0, 5.0)


def test_with_the_output_power_it_asks_for_exactly_what_it_planned() -> None:
    bank = day((0, DEAR), (3, CHEAP), load_kw=1.0)

    exact = order(bank, output="power")

    assert exact.battery_low_kw.item() == exact.battery_high_kw.item() == pytest.approx(-1.0)


@pytest.mark.parametrize(
    ("lacks", "asked"),
    [
        pytest.param(3.0, 3.0, id="all of it in the first row, because later is not cheaper"),
        pytest.param(0.6, 1.4, id="what is under the least power of the charger, at that power"),
        pytest.param(0.0, 0.0, id="nothing"),
    ],
)
def test_a_car_gets_what_it_lacks_with_a_power_that_its_charger_can_give(lacks: float, asked: float) -> None:
    bank = with_session(day(), first=NOW, rows=6, arrival=20.0, target=20.0 + 0.8 * lacks)

    assert order(bank).device_kw[0, 0, CAR] == pytest.approx(asked)


def test_pieces_too_small_for_the_charger_are_gathered_in_fewer_rows() -> None:
    """The home takes 1 kW and already pays a peak of 2 kW, and the car needs 3 kWh in three rows.

    With 1 kW in each row the peak would not go up, but the charger starts at 1.4 kW. That energy fills two rows at the
    least power, and what is left over goes to both of them: 1.5 kW, and a peak of 2.5 kW.
    """
    bank = replace(day(load_kw=1.0), peak_price=np.array([4.0]))
    bank = with_batteries(bank, power_kw=np.array([[0.0]]))
    bank = with_session(bank, first=NOW, rows=3, arrival=20.0, target=20.0 + 0.8 * 3)

    _, plan = plan_of(view_of(bank, peak_kw=np.array([[2.0]])))

    assert plan.device_kw[:4, 0, CAR].tolist() == pytest.approx([1.5, 1.5, 0.0, 0.0])
    assert plan.x.peak[0].item() == pytest.approx(2.5)


def test_the_peak_that_is_already_paid_is_free_and_the_one_of_the_next_month_starts_again() -> None:
    """Two rows are left of this month, whose peak is already 5 kW. The home takes 1 kW and the car needs 14 kWh in 5 rows.

    Up to 5 kW nothing more is paid this month: 4 kW for the car in each row. The other 6 kWh go in the three rows of the
    next month, and their peak is the least there can be: 2 kW for the car and 1 for the home. One more kW in this month
    would save only two thirds of one in the next.
    """
    turn = np.concatenate([np.arange(NOW + 2, 0, -1), np.arange(72 - NOW - 2, 0, -1)])
    bank = day(load_kw=1.0, period_rows_left=turn)
    bank = replace(bank, peak_price=np.array([4.0]), peak_share=np.array([0.5]))
    bank = with_batteries(bank, power_kw=np.array([[0.0]]))
    bank = with_session(bank, first=NOW, rows=5, arrival=20.0, target=20.0 + 0.8 * 14)

    view = view_of(bank, peak_kw=np.array([[5.0]]))
    window, plan = plan_of(view)

    assert plan.device_kw[:6, 0, CAR].tolist() == pytest.approx([4, 4, 2, 2, 2, 0])
    assert plan.x.peak.ravel().tolist() == pytest.approx([5, 3])
    assert window.peak_price == 2.0
    assert mpc().act(view).device_kw[0, 0, CAR] == pytest.approx(4.0)


def test_two_communities_of_a_batch_with_different_tariffs_get_their_own_plan() -> None:
    bank = still_bank(scenarios=2)
    bank = with_series(bank, load_kw=1.0, home_import_kw=np.array([4.0, np.inf])[:, None, None])
    bank = with_series(bank, community_import_kw=np.array([4.0, np.inf])[:, None])
    bank = with_batteries(bank, power_kw=np.zeros((2, 1)))
    bank = replace(bank, peak_price=np.array([10.0, 0.0]))
    for g in range(2):
        bank = with_session(bank, where=(g, 0, CAR), first=NOW, rows=10, arrival=20.0, target=20.0 + 0.8 * 15)

    asked = mpc().act(view_of(bank)).device_kw[:, 0, CAR]

    # The first one pays for its peak, so it spreads 15 kWh over ten hours. The other one has no reason to wait.
    assert asked.tolist() == pytest.approx([1.5, 7.0])


# --- There is always a plan


def parked(bank: ScenarioBank, *, rows: int = 6, arrival: float = 20.0, target: float = 30.0) -> ScenarioBank:
    return with_session(bank, first=NOW, rows=rows, arrival=arrival, target=target)


EVENING = day((6, DEAR), (12, CHEAP), load_kw=1.0)
HARD = {
    "a car that comes almost empty": parked(EVENING, rows=2, arrival=0.0),
    "a car that asks for more than what fits": parked(EVENING, rows=3, target=60.0),
    "more demand than the limits": parked(with_series(EVENING, load_kw=6.0, home_import_kw=4.0, community_import_kw=3.0)),
    "a price below zero": parked(with_series(EVENING, buy=-0.10, sell=-0.10)),
    "sun that cannot be sold": parked(with_series(EVENING, pv_kw=9.0, home_export_kw=0.0, community_export_kw=0.0)),
}


def car_kw(bank: ScenarioBank, forecaster: str) -> list[float]:
    """What the car takes in every row of the first day, if there is a plan in all of them."""
    control = mpc()
    trace = run_episodes(simulate(bank, forecaster=forecaster), control, boxes())
    assert control.failures.tolist() == [0]
    return trace.flows.unit_kw[:, 0, 0, 1 + CAR].tolist()


@pytest.mark.parametrize("forecaster", ["perfect", "persistence"])
@pytest.mark.parametrize("bank", HARD.values(), ids=HARD)
def test_there_is_a_plan_in_every_row(bank: ScenarioBank, forecaster: str) -> None:
    assert len(car_kw(bank, forecaster)) == 24


@pytest.mark.parametrize(("case", "rows"), [("a car that comes almost empty", 2), ("a car that asks for more than what fits", 3)])
def test_a_car_that_cannot_get_all_it_wants_gets_all_there_is(case: str, rows: int) -> None:
    assert car_kw(HARD[case], "persistence")[:rows] == pytest.approx([7.0] * rows)


def test_a_car_waits_while_the_home_is_already_over_its_limit() -> None:
    assert car_kw(HARD["more demand than the limits"], "perfect") == [0.0] * 24


def test_selling_dearer_than_buying_is_refused() -> None:
    with pytest.raises(ValueError, match="a sold kWh is worth more than a bought one"):
        order(day(sell=0.21))


# --- What it costs


def money(window: Window, plan: Solution, hours: float) -> float:
    """What the plan costs, without the hair that breaks the ties."""
    wait = EARLY * hours * np.arange(window.buy.size)
    return plan.cost - float(wait @ (plan.x.charge + plan.x.discharge + plan.x.taken.sum(-1)).sum(-1))


@pytest.mark.parametrize("seed", range(3))
def test_with_the_future_known_and_a_constant_efficiency_it_pays_what_it_planned(seed: int) -> None:
    """Nothing happens after the first day, so all the plans that come later are the end of the first one."""
    rng, lit = np.random.default_rng(seed), np.zeros((1, 72, 1))
    lit[:, NOW : NOW + 24] = 1.0
    bank = still_bank(homes=2)
    bank = with_series(
        bank,
        load_kw=rng.uniform(0.0, 3.0, (1, 72, 2)) * lit,
        pv_kw=np.maximum(rng.uniform(-4.0, 4.0, (1, 72, 2)), 0.0) * lit,
        buy=np.concatenate([np.full(24, 0.3), rng.uniform(0.1, 0.5, 24), np.full(24, 0.3)]),
        sell=0.05,
        home_import_kw=6.0,
        community_import_kw=8.0,
        period_rows_left=np.concatenate([np.arange(NOW + 9, 0, -1), np.arange(72 - NOW - 9, 0, -1)]),
    )
    bank = with_batteries(bank, wear_price=np.array([[0.02, 0.04]]))
    bank = replace(bank, peak_price=np.array([1.0]), peak_floor_kw=np.array([2.0]))
    for home in range(2):
        first = NOW + int(rng.integers(0, 12))
        bank = with_session(bank, where=(0, home, CAR), first=first, rows=11, arrival=10.0, target=10.0 + 0.8 * 20)
    bank = with_devices(bank, least_kw=np.zeros_like(bank.devices.least_kw))
    settings: dict[str, Any] = {"final_value": 0.0, "output": "power", "charge_curve": [[0.0, 1.0], [1.0, 1.0]]}

    trace = run_episodes(simulate(bank, forecaster="perfect"), mpc(**settings), boxes())
    planned = money(*plan_of(view_of(bank), **settings), 1.0)

    flows = trace.flows
    left = float((flows.battery_kwh[-1] - bank.batteries.start_kwh).sum()) * float(bank.series.buy[0, 24:48].mean())
    assert float(bill(trace, bank).sum()) + left == pytest.approx(planned, rel=1e-6)
    assert flows.missing_kwh.sum() < 1e-6
    assert np.ptp(flows.battery_kwh) > 3  # the battery really has something to do


def played(control: str, bank: ScenarioBank, forecaster: str) -> StepRecord:
    return run_episodes(simulate(bank, forecaster=forecaster), rule(control), boxes())


def test_with_a_perfect_forecast_it_beats_the_rule_in_the_invented_community() -> None:
    bank = community(scenarios=6, homes=4, days=3)
    plan, tuned = played("mpc", bank, "perfect"), played("tuned-rule", bank, "perfect")

    assert (bill(plan, bank).sum(1) < bill(tuned, bank).sum(1)).all()
    used = [ServiceBudgets().costs(trace).sum((0, 1, 2)) for trace in (plan, tuned)]
    assert (used[0] <= used[1] + 1e-6).all()


# --- When something goes wrong


class Breaks:
    """A forecast that stops being a number at some row."""

    causal = False

    def __init__(self, forecaster: Forecaster, row: int) -> None:
        self._forecaster, self._row = forecaster, row

    def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
        ahead = self._forecaster.outlook(scenario, row, horizon)
        return replace(ahead, load_kw=np.where(row[:, None, None] >= self._row, np.nan, ahead.load_kw))


def walk(control: Mpc, bank: ScenarioBank, *, breaks_at: int, rows: int, forecaster: str = "perfect") -> list[Order]:
    simulator = simulate(bank, forecaster=forecaster)
    everyone = np.arange(len(bank.ids))
    simulator.place(everyone, Start(scenario=everyone))
    control.reset(everyone, 0)
    orders: list[Order] = []
    for _ in range(rows):
        view = simulator.view()
        orders.append(control.act(replace(view, forecaster=Breaks(view.forecaster, breaks_at))))
        simulator.advance(orders[-1], simulator.request(orders[-1]))
    return orders


def test_a_solver_that_gives_up_leaves_the_community_with_self_consumption(caplog: pytest.LogCaptureFixture) -> None:
    bank = with_session(day((3, DEAR), load_kw=1.0), first=NOW, rows=10, arrival=20.0, target=30.0)
    lost, view = mpc(most_iterations=1), view_of(bank)

    asked, simple = lost.act(view), rule("self-consumption").act(view)

    assert asked.battery_low_kw.tolist() == simple.battery_low_kw.tolist() == [[-5.0]]
    assert asked.device_kw.tolist() == simple.device_kw.tolist()
    assert lost.failures.tolist() == [1]
    assert "the solver found no plan, so it goes on with self-consumption" in caplog.text


def test_without_a_new_plan_it_goes_on_with_the_last_one_and_counts_it(caplog: pytest.LogCaptureFixture) -> None:
    prices = [(0, 0.20), (1, 0.30), (2, 0.20), (3, 0.30), (4, 0.20), (5, 0.60), (10, 0.20)]
    bank = with_session(day(*prices, load_kw=1.0), first=NOW, rows=10, arrival=20.0, target=33.0)
    healthy, broken = mpc(), mpc()

    wanted = walk(healthy, bank, breaks_at=99, rows=6)
    asked = walk(broken, bank, breaks_at=NOW + 2, rows=6)

    # With the future known, the row that is now in the last plan and in a new one is the same.
    for new, old in zip(wanted, asked, strict=True):
        assert old.battery_low_kw == pytest.approx(new.battery_low_kw)
        assert old.device_kw == pytest.approx(new.device_kw)
    assert len({order.device_kw[0, 0, CAR] for order in asked}) > 1
    assert (healthy.failures.tolist(), broken.failures.tolist()) == ([0], [4])
    assert "it goes on with the last plan" in caplog.text


def test_the_last_plan_is_no_good_if_somebody_it_did_not_know_has_come() -> None:
    """It ends up as self-consumption, which spreads the 12.5 kWh the car takes over its ten rows, or gives its least power."""
    bank = with_session(day(), first=NOW + 1, rows=10, arrival=20.0, target=30.0)
    control = mpc()

    _, asked = walk(control, bank, breaks_at=NOW + 1, rows=2, forecaster="persistence")

    assert asked.device_kw[0, 0, CAR] == pytest.approx(1.4)
    assert control.failures.tolist() == [1]


def test_a_copy_that_begins_again_forgets_its_plan_and_its_count() -> None:
    bank = day(load_kw=1.0)
    control, view = mpc(most_iterations=1), view_of(bank)
    control.act(view)

    control.reset(np.array([0]), 0)

    control.act(view)
    assert control.failures.tolist() == [1]


def test_the_rows_with_charge_and_discharge_at_once_are_counted() -> None:
    """If somebody pays for every kWh that is bought, losing them in the battery is good business."""
    normal, paid = mpc(), mpc()

    normal.act(view_of(day((3, DEAR), load_kw=1.0)))
    paid.act(view_of(day((0, -0.30), (24, CHEAP), load_kw=1.0, sell=-0.30)))

    assert (normal.overlaps.tolist(), paid.overlaps.tolist()) == ([0], [1])
