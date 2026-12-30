"""Every signal that the shield watches, with a case that sets it off, another that does not, and what it does then."""

from dataclasses import replace
from math import nan

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Order
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Flows, Simulator, Start
from energypilot.outcomes.budgets import Budgets
from energypilot.safety.projection import project
from energypilot.safety.shield import Shield
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import play_row, run_episodes
from tests.contracts.banks import still_bank, with_batteries, with_series, with_session
from tests.contracts.doubles import NoForecast, Scripted
from tests.contracts.pieces import simulate
from tests.safety.guarded import FIRST_ROW, SPARE_KW, Asks, guarded, in_rows, rows_of, shield

IDLE = Asks()


# Residual: it counts, and keeps what there was ------------------------------------------------------------------------


def overloaded(*loads_kw: float, rows: int = 3) -> ScenarioBank:
    """One home for each load. It may take 5 kW, and its battery has nothing to give."""
    bank = with_series(still_bank(scenarios=len(loads_kw), rows=rows), load_kw=np.array(loads_kw)[:, None, None])
    return with_batteries(with_series(bank, home_import_kw=5.0), start_kwh=np.ones((len(loads_kw), 1)))


def test_every_row_that_exceeds_a_limit_by_more_than_a_watt_is_counted() -> None:
    layer = shield()

    done = guarded(overloaded(8.0), IDLE, layer)

    assert [(alarm.signal, alarm.effect, alarm.copy, alarm.row) for alarm in layer.alarms] == [
        ("residual", "count", 0, FIRST_ROW + t) for t in range(3)
    ]
    assert [alarm.value for alarm in layer.alarms] == pytest.approx([3.0] * 3)
    assert not done.ruling.replaced.any()


@pytest.mark.parametrize(("watts", "times"), [(0.9, 0), (1.1, 3)])
def test_from_one_watt_on(watts: float, times: int) -> None:
    layer = shield()

    guarded(overloaded(5.0 + watts / 1000), IDLE, layer)

    assert (len(layer.alarms), len(layer.breaches)) == (times, times)


def test_what_there_was_is_enough_to_decide_again() -> None:
    """Of the two communities, only the second one exceeds its limit, and it is kept without the other."""
    sun = np.array([0.0] * (FIRST_ROW + 1) + [2.0] * 26)  # it comes out in the second row
    layer = shield()
    done = guarded(with_series(overloaded(0.0, 8.0), pv_kw=sun[:, None]), Asks(lambda _: 1.0), layer)

    for t, breach in enumerate(layer.breaches):
        case, told = breach.case, breach.ruling
        power, excess = project(case.requested_kw, case.limits, deadline=False, least_kw=case.view.devices.least_kw)
        assert (case.view.scenario.tolist(), case.view.row.tolist()) == ([1], [FIRST_ROW + t])
        assert excess.tolist() == told.residual_kw.tolist() == [pytest.approx([3.0, 1.0, 1.0][t])]
        assert power.tolist() == told.power_kw.tolist() == [done.ruling.power_kw[t, 1].tolist()]
    assert len(layer.breaches) == 3


# Interventions: a warning in the day that has three times the usual ones ----------------------------------------------


def small(rows: int, *, step_hours: float = 1.0) -> ScenarioBank:
    """A home that may take 1 kW, with a battery that never fills up."""
    bank = with_series(still_bank(rows=rows, step_hours=step_hours), home_import_kw=1.0)
    return with_batteries(bank, capacity_kwh=np.full((1, 1), 100.0))


def moved(*rows: int, days: int = 1, step_hours: float = 1.0, asked_kw: float = 1.5) -> Shield:
    """The shield after a control that asks in those rows for more than what fits. The usual rate is 5 %."""
    layer = shield(usual_interventions=0.05)
    bank = small(round(24 * days / step_hours), step_hours=step_hours)
    guarded(bank, Asks(in_rows(*rows, power=asked_kw)), layer)
    return layer


def test_a_day_with_three_times_the_usual_interventions_is_warned() -> None:
    layer = moved(1, 5, 9, 13, 17)

    (alarm,) = layer.alarms
    assert (alarm.signal, alarm.effect, alarm.row) == ("interventions", "warn", FIRST_ROW + 13)
    assert (alarm.value, alarm.threshold) == pytest.approx((4 / 24, 0.15))


def test_one_with_less_is_not() -> None:
    assert moved(1, 5, 9).alarms == ()


def test_each_day_is_counted_apart() -> None:
    assert moved(20, 23, 24, 26, days=2).alarms == ()
    assert rows_of(moved(1, 2, 3, 4, 25, 26, 27, 28, days=2), "interventions") == [4, 28]


def test_a_day_has_as_many_rows_as_it_takes() -> None:
    assert moved(1, 5, 9, 13, step_hours=0.25).alarms == ()
    assert [alarm.row - 96 for alarm in moved(*range(15), step_hours=0.25).alarms] == [14]


def test_an_episode_counts_its_days_from_its_own_beginning() -> None:
    """The first one ends at noon with three interventions, which are not of the first day of the second."""
    layer = shield(usual_interventions=0.05)

    guarded(small(12), Asks(in_rows(0, 1, 2, power=1.5)), layer)
    guarded(small(24), Asks(in_rows(9, 10, 13, 14, power=1.5)), layer)

    assert rows_of(layer, "interventions") == [14]


def test_less_than_a_watt_is_not_an_intervention() -> None:
    assert moved(*range(24), asked_kw=1.0009).alarms == ()
    assert rows_of(moved(*range(24), asked_kw=1.0011), "interventions") == [3]


def test_without_a_usual_rate_nobody_counts_them() -> None:
    layer = shield()

    guarded(with_series(still_bank(), home_import_kw=1.0), Asks(lambda _: 1.5), layer)

    assert layer.alarms == ()


# Budgets: the fallback is in command while what is spent goes ahead of the week ---------------------------------------


def forgotten(*, homes: int = 1, rows: int = 12) -> ScenarioBank:
    """A car that comes with 10 kWh, wants 21.2 and leaves after two hours. If nobody charges it, it lacks 11.2 kWh."""
    return with_session(still_bank(homes=homes, rows=rows), first=FIRST_ROW, rows=2, arrival=10.0, target=21.2)


# In six hours this budget allows for the 11.2 kWh: 313.6 / 168 * 6.
SIX_HOURS = Budgets(service_kwh=313.6, request_kwh=1e6)


def test_what_is_missing_gives_the_command_to_the_fallback_until_the_week_catches_up() -> None:
    layer = shield(budgets=SIX_HOURS)

    done = guarded(forgotten(), IDLE, layer)

    assert np.flatnonzero(done.ruling.replaced[:, 0]).tolist() == [2, 3, 4, 5]
    (alarm,) = layer.alarms
    assert (alarm.signal, alarm.effect, alarm.row) == ("service_kwh", "fallback", FIRST_ROW + 1)
    assert (alarm.value, alarm.threshold) == pytest.approx((11.2, 313.6 * 2 / 168), abs=2e-3)


def test_what_the_week_already_allows_does_not() -> None:
    layer = shield(budgets=Budgets(service_kwh=11.2 * 168 / 2, request_kwh=1e6))

    done = guarded(forgotten(), IDLE, layer)

    assert layer.alarms == ()
    assert not done.ruling.replaced.any()


def test_without_budgets_nobody_counts_what_is_spent() -> None:
    layer = shield()

    assert not guarded(forgotten(), IDLE, layer).ruling.replaced.any()
    assert layer.alarms == ()


def test_the_budget_is_for_each_home_so_two_of_them_have_twice_as_much() -> None:
    done = guarded(forgotten(homes=2), IDLE, shield(budgets=SIX_HOURS))

    assert np.flatnonzero(done.ruling.replaced[:, 0]).tolist() == [2]


def test_what_is_asked_for_above_the_connection_is_the_other_budget() -> None:
    """One kilowatt too much for an hour. The filter takes it away, but the control asked for it."""
    bank = with_series(still_bank(rows=12), home_import_kw=1.0)
    layer = shield(budgets=Budgets(service_kwh=0.0, request_kwh=168 / 4))

    done = guarded(bank, Asks(in_rows(0, power=2.0)), layer)

    assert np.flatnonzero(done.ruling.replaced[:, 0]).tolist() == [1, 2, 3]
    assert [(alarm.signal, alarm.effect, alarm.row) for alarm in layer.alarms] == [("request_kwh", "fallback", FIRST_ROW)]


def test_every_week_begins_with_nothing_spent() -> None:
    layer = shield(budgets=Budgets(service_kwh=1.0, request_kwh=1e6))

    done = guarded(forgotten(rows=170), IDLE, layer)

    assert np.flatnonzero(done.ruling.replaced[:, 0]).tolist() == list(range(2, 168))


# Observation, order and distance: the fallback is in command while they last ------------------------------------------


@pytest.mark.parametrize(
    ("control", "signal", "value", "threshold"),
    [
        pytest.param(Asks(trusted=lambda row: ~np.isin(row, [1, 2, 4])), "observation", 1.0, 0.0, id="observation"),
        pytest.param(Asks(in_rows(1, 2, 4, power=nan)), "order", 2.0, 0.0, id="order"),
        pytest.param(Asks(in_rows(1, 2, 4, power=4.0)), "distance", 3.0, 2.0, id="distance"),
    ],
)
def test_a_reason_to_change_hands_sounds_when_it_begins(control: Asks, signal: str, value: float, threshold: float) -> None:
    layer = shield()

    done = guarded(with_series(still_bank(rows=6), home_import_kw=1.0), control, layer)

    assert np.flatnonzero(done.ruling.replaced[:, 0]).tolist() == [1, 2, 4]
    assert rows_of(layer, signal) == [1, 4]
    assert {(a.signal, a.effect, a.value, a.threshold) for a in layer.alarms} == {(signal, "fallback", value, threshold)}


def test_without_a_reason_nothing_sounds() -> None:
    layer = shield()

    guarded(with_series(still_bank(rows=6), home_import_kw=1.0), Asks(lambda _: 1.5), layer)

    assert layer.alarms == ()


# Equipment: a warning when the battery does not do what it is told ----------------------------------------------------


class Tired(BatchSimulator):
    """The battery of each home takes a little less than what it is told."""

    lacks_kw: tuple[float, float] = (0.0, 0.0)

    def advance(self, order: Order, power_kw: Floats) -> Flows:
        flows = super().advance(order, power_kw)
        unit = flows.unit_kw.copy()
        unit[..., 0] -= self.lacks_kw
        return replace(flows, unit_kw=unit)


@pytest.mark.parametrize(("lacks_kw", "sounds"), [((0.0, 0.06), True), ((0.04, 0.04), False)], ids=["one", "none"])
def test_a_battery_that_does_not_follow_is_warned(lacks_kw: tuple[float, float], sounds: bool) -> None:
    """The nominal power of both is 5 kW, and one hundredth of it is 0.05."""
    simulator, layer = Tired(still_bank(homes=2, rows=3), NoForecast(), 1), shield()
    simulator.lacks_kw = lacks_kw

    run_episodes(simulator, Asks(lambda _: 1.0), layer)

    assert [(a.signal, a.effect, a.row) for a in layer.alarms] == [("equipment", "warn", FIRST_ROW)] * sounds
    assert [a.value for a in layer.alarms] == pytest.approx([0.06 / 5.0] * sounds)


def test_a_home_without_a_battery_has_nothing_to_follow() -> None:
    bank = with_batteries(
        still_bank(rows=2), capacity_kwh=np.zeros((1, 1)), power_kw=np.zeros((1, 1)), start_kwh=np.zeros((1, 1))
    )
    layer = shield()

    guarded(bank, IDLE, layer)

    assert layer.alarms == ()


# Decision time: a warning ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("most", "sounds"), [(100.0, True), (200.0, False), (None, False)])
def test_a_control_that_takes_too_long_is_warned(most: float | None, sounds: bool) -> None:
    simulator, layer = begun(still_bank()), shield(most_decision_ms=most)
    layer.reset(np.array([0]))
    view = simulator.view()

    play_row(simulator, view, IDLE.act(view), layer, decision_ms=150.0)

    assert [(a.signal, a.effect, a.value, a.threshold) for a in layer.alarms] == [("decision_ms", "warn", 150.0, 100.0)] * sounds


def begun(bank: ScenarioBank, *, copies: int = 1) -> Simulator:
    simulator = simulate(bank, copies=copies)
    simulator.place(np.arange(copies), Start(scenario=np.zeros(copies, np.int64)))
    return simulator


# Deadlines, if the shield keeps to them -------------------------------------------------------------------------------


@pytest.mark.parametrize(("import_kw", "rows"), [(5.0, [0, 1]), (7.0, [])])
def test_a_deadline_that_does_not_fit_is_counted(import_kw: float, rows: list[int]) -> None:
    bank = with_batteries(with_series(forgotten(rows=2), home_import_kw=import_kw), start_kwh=np.ones((1, 1)))
    layer = shield(deadline=True, most_distance_kw=99.0)

    guarded(bank, IDLE, layer)

    assert rows_of(layer, "deadline") == rows
    assert {(a.signal, a.effect) for a in layer.alarms} == ({("deadline", "count")} if rows else set())


# The memory of each copy ----------------------------------------------------------------------------------------------


def test_a_copy_that_begins_again_forgets_and_the_others_do_not() -> None:
    simulator, layer = begun(forgotten(rows=24), copies=2), shield(budgets=SIX_HOURS)
    spare = Scripted([(SPARE_KW, 0.0)] * 24)

    def play(rows: int) -> list[list[bool]]:
        """Who has decided in each copy, row by row: the fallback or not."""
        told: list[list[bool]] = []
        for _ in range(rows):
            view = simulator.view()
            told.append(play_row(simulator, view, IDLE.act(view), layer, fallback=spare).ruling.replaced.tolist())
        return told

    layer.reset(np.arange(2))
    assert play(3) == [[False, False], [False, False], [True, True]]
    before = [alarm for alarm in layer.alarms if alarm.copy == 1]

    simulator.place(np.array([0]), Start(scenario=np.array([0]), row=np.array([FIRST_ROW + 4])))
    layer.reset(np.array([0]))

    assert list(layer.alarms) == before
    assert len(before) == 1
    assert play(4) == [[False, True], [False, True], [False, True], [False, False]]


def test_a_reason_that_lasts_sounds_again_only_in_the_copy_that_begins_again() -> None:
    simulator, layer = begun(still_bank(), copies=2), shield()
    doubts, spare = Asks(trusted=lambda _: False), Scripted([(SPARE_KW, 0.0)] * 4)

    for copies in (np.arange(2), np.array([0])):
        simulator.place(copies, Start(scenario=np.zeros(copies.size, np.int64)))
        layer.reset(copies)
        for _ in range(2):
            view = simulator.view()
            play_row(simulator, view, doubts.act(view), layer, fallback=spare)

    assert [(alarm.copy, alarm.row) for alarm in layer.alarms] == [(0, FIRST_ROW), (1, FIRST_ROW)]


def test_when_nobody_begins_nobody_forgets() -> None:
    layer = shield()
    guarded(overloaded(8.0), IDLE, layer)

    layer.reset(np.array([], np.int64))

    assert rows_of(layer, "residual") == [0, 1, 2]


def test_it_forgets_the_communities_that_are_no_longer_there() -> None:
    layer = shield(budgets=SIX_HOURS, usual_interventions=0.05)

    guarded(overloaded(8.0, 8.0), IDLE, layer)
    guarded(overloaded(8.0), IDLE, layer)

    assert [(alarm.signal, alarm.copy) for alarm in layer.alarms] == [("residual", 0)] * 3


def test_a_community_whose_scenario_is_over_is_not_watched() -> None:
    bank = with_series(still_bank(scenarios=2, rows=4), load_kw=8.0, home_import_kw=5.0)
    bank = with_batteries(replace(bank, last_row=bank.first_row + np.array([2, 4])), start_kwh=np.ones((2, 1)))
    layer = shield(usual_interventions=0.0, most_decision_ms=1e-9)

    guarded(bank, Asks(lambda row: np.where(row >= 2, nan, 0.0)), layer)

    assert {alarm.row - FIRST_ROW for alarm in layer.alarms if alarm.copy == 0} == {0, 1}
    assert {alarm.row - FIRST_ROW for alarm in layer.alarms if alarm.copy == 1} == {0, 1, 2, 3}
