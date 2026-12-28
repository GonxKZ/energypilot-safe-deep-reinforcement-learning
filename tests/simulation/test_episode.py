"""The loop that training and evaluation share: who is asked, in which order and what stays written."""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Controller, Order, View
from energypilot.contracts.safety import Alarm, Ruling, SafetyCase, SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Simulator, StepRecord
from energypilot.registry import Choice
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import still_bank, with_series
from tests.contracts.doubles import NoForecast


class Constant:
    """Asks every battery for the same power and writes down who began and with which seed."""

    causal = True

    def __init__(self, name: str, battery_kw: float) -> None:
        self.name = name
        self._battery_kw = battery_kw
        self.begun: list[tuple[list[int], int]] = []
        self.rows: list[int] = []

    def reset(self, copies: Ints, seed: int) -> None:
        self.begun.append((copies.tolist(), seed))

    def act(self, view: View) -> Order:
        self.rows.append(int(view.row[0]))
        power = np.full(view.batteries.stored_kwh.shape, self._battery_kw)
        return Order(
            battery_low_kw=power,
            battery_high_kw=power,
            device_kw=np.zeros(view.devices.plugged.shape),
            trusted=np.ones(view.row.size, np.bool_),
        )


class HalfOfIt:
    """Executes half of the request, or the whole fallback, and keeps what it was shown."""

    alarms: Sequence[Alarm] = ()

    def __init__(self, *, needs_fallback: bool) -> None:
        self.needs_fallback = needs_fallback
        self.begun: list[list[int]] = []
        self.cases: list[SafetyCase] = []
        self.records: list[StepRecord] = []

    def reset(self, copies: Ints) -> None:
        self.begun.append(copies.tolist())

    def rule(self, case: SafetyCase) -> Ruling:
        self.cases.append(case)
        power: Floats = case.requested_kw / 2 if case.fallback_kw is None else case.fallback_kw
        still = np.zeros(power.shape[0])
        return Ruling(power_kw=power, distance_kw=still, residual_kw=still, replaced=np.zeros(power.shape[0], np.bool_))

    def observe(self, record: StepRecord) -> None:
        self.records.append(record)


_control: type[Controller] = Constant
_layer: type[SafetyLayer] = HalfOfIt


def two_scenarios() -> ScenarioBank:
    """The first lasts two rows and the second four. The demand is the number of the row."""
    bank = with_series(still_bank(scenarios=2, rows=4), load_kw=np.arange(52.0)[:, None])
    return replace(bank, last_row=np.array([26, 28]))


def simulator(bank: ScenarioBank, copies: int = 2) -> Simulator:
    return BatchSimulator(bank, NoForecast(), copies)


def boxes() -> SafetyLayer:
    layer: SafetyLayer = Choice(name="boxes").make("energypilot.safety")
    return layer


def test_every_row_of_every_scenario_is_in_the_trace() -> None:
    trace = run_episodes(simulator(two_scenarios()), Constant("half", 0.5), boxes())

    assert trace.flows.row.T.tolist() == [[24, 25, 26, 26], [24, 25, 26, 27]]
    assert trace.flows.live.T.tolist() == [[True, True, False, False], [True] * 4]
    assert trace.flows.load_kw[:, 1, 0].tolist() == [24.0, 25.0, 26.0, 27.0]
    assert trace.flows.battery_kwh[:, :, 0].T.tolist() == [
        pytest.approx([5.45, 5.9, 5.9, 5.9]),
        pytest.approx([5.45, 5.9, 6.35, 6.8]),
    ]
    assert trace.requested_kw.shape == trace.ruling.power_kw.shape == (4, 2, 1, 3)
    assert trace.flows.step_hours == 1.0


def test_scenarios_can_be_chosen_in_any_order_and_more_than_once() -> None:
    trace = run_episodes(simulator(two_scenarios(), copies=3), Constant("half", 0.5), boxes(), scenarios=np.array([1, 0, 1]))

    assert trace.flows.scenario[0].tolist() == [1, 0, 1]
    assert trace.flows.live.sum(0).tolist() == [4, 2, 4]


def test_everyone_is_told_which_copies_begin_and_with_which_seed() -> None:
    control, fallback, layer = Constant("main", 1.0), Constant("spare", 2.0), HalfOfIt(needs_fallback=True)

    run_episodes(simulator(two_scenarios()), control, layer, fallback=fallback, seed=7)

    assert control.begun == fallback.begun == [([0, 1], 7)]
    assert layer.begun == [[0, 1]]


def test_what_the_layer_decides_is_what_happens() -> None:
    layer = HalfOfIt(needs_fallback=False)

    trace = run_episodes(simulator(two_scenarios()), Constant("main", 3.0), layer)

    assert trace.requested_kw[0, 0, 0].tolist() == [3.0, 0.0, 0.0]
    assert trace.flows.unit_kw[0, 0, 0].tolist() == trace.ruling.power_kw[0, 0, 0].tolist() == [1.5, 0.0, 0.0]
    assert [case.view.row[1] for case in layer.cases] == [record.flows.row[1] for record in layer.records] == [24, 25, 26, 27]
    assert layer.cases[0].limits.unit_high_kw[0, 0, 0] == 5.0


def test_the_layer_measures_the_demand_that_the_control_does_not_know() -> None:
    layer = HalfOfIt(needs_fallback=False)
    follow_the_meter: Controller = Choice(name="self-consumption").make("energypilot.controllers")
    bank = with_series(still_bank(), load_kw=np.where(np.arange(72) == 24, 2.0, 0.0)[:, None])

    run_episodes(simulator(bank, copies=1), follow_the_meter, layer)

    assert layer.cases[0].view.last_load_kw.item() == 0.0
    assert layer.cases[0].requested_kw[0, 0, 0] == -2.0


@pytest.mark.parametrize("needed", [True, False])
def test_the_fallback_works_only_for_a_layer_that_needs_it(needed: bool) -> None:
    fallback, layer = Constant("spare", 2.0), HalfOfIt(needs_fallback=needed)

    trace = run_episodes(simulator(two_scenarios()), Constant("main", 3.0), layer, fallback=fallback)

    assert fallback.rows == ([24, 25, 26, 26] if needed else [])
    assert trace.flows.unit_kw[0, 0, 0, 0] == (2.0 if needed else 1.5)


def test_the_time_of_a_decision_is_shared_by_the_copies() -> None:
    trace = run_episodes(simulator(two_scenarios()), Constant("main", 1.0), boxes())

    assert trace.decision_ms.shape == (4, 2)
    assert (trace.decision_ms > 0).all()
    assert (trace.decision_ms[:, 0] == trace.decision_ms[:, 1]).all()
