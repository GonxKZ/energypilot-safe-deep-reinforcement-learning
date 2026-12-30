"""What a control and a bound have to fulfil in the common loop."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Controller, Oracle, Order, Plan, View
from energypilot.contracts.safety import SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Simulator, Start, StepRecord
from energypilot.controllers.follow import Follow
from energypilot.simulation.episode import play_row, run_episodes, stack
from tests.contracts.compare import arrays_of, assert_same
from tests.contracts.futures import moments, other_future
from tests.contracts.pieces import boxes, community, lone_battery, rule, simulate

WATT_HOUR = 1e-3  # in kWh; the solvers have their own tolerance


class Witness:
    """Stands in front of a control and writes down what it is shown and what it asks for."""

    def __init__(self, control: Controller) -> None:
        self.name, self.causal, self._control = control.name, control.causal, control
        self.shown: list[dict[str, Any]] = []
        self.asked: list[dict[str, Any]] = []

    def reset(self, copies: Ints, seed: int) -> None:
        self._control.reset(copies, seed)

    def act(self, view: View) -> Order:
        shown = {path: array.copy() for path, array in arrays_of(view).items() if not path.startswith("forecaster")}
        order = self._control.act(view)
        assert_same(shown, view, "the control changes the view it is given", atol=0)
        _check_order(order, view)
        self.shown.append(shown)
        self.asked.append(arrays_of(order))
        return order


def _check_order(order: Order, view: View) -> None:
    copies, homes, devices = view.devices.plugged.shape
    expected = {"battery_low_kw": (copies, homes), "battery_high_kw": (copies, homes), "device_kw": (copies, homes, devices)}
    for name, array in arrays_of(order).items():
        shape = expected.get(name, (copies,))
        assert array.shape == shape, f"{name} has the shape {array.shape}, not {shape}"
        assert np.isfinite(array).all(), f"{name} has values that are not finite"
    assert order.trusted.dtype == np.bool_, f"trusted is {order.trusted.dtype}"
    assert (order.battery_low_kw <= order.battery_high_kw).all(), "the floor of the battery is above its ceiling"


def check_controller(control: Controller, *, bank: ScenarioBank | None = None, forecaster: str = "persistence") -> None:
    """Orders that make sense, a memory for each copy and, if the control says that it is causal, no look at the future."""
    bank = bank or community()
    assert control.name
    check_restarts(Witness(control), boxes(), bank=bank, forecaster=forecaster)  # first, while it has nothing to remember
    seen = _watch(control, bank, forecaster)
    if control.causal:
        cut = moments(bank)
        again = _watch(control, other_future(bank, cut), forecaster)
        for shown, asked, other_shown, other_asked in zip(seen.shown, seen.asked, again.shown, again.asked, strict=True):
            until = shown["row"] <= cut
            assert_same(shown, other_shown, "the view changes with what has not happened yet", where=until)
            assert_same(asked, other_asked, "a causal control changes its order with what has not happened yet", where=until)


def _watch(control: Controller, bank: ScenarioBank, forecaster: str) -> Witness:
    witness = Witness(control)
    run_episodes(simulate(bank, forecaster=forecaster), witness, boxes())
    return witness


def check_restarts(control: Controller, layer: SafetyLayer, *, bank: ScenarioBank, forecaster: str = "persistence") -> None:
    """Copies that begin again leave the others alone, and go on as if they had just been created."""
    simulator = simulate(bank, copies=6, forecaster=forecaster)
    quiet = _walk(control, layer, simulator, {})
    busy = _walk(control, layer, simulator, {5: {1: 3}, 9: {2: 20, 4: 11}, 14: {1: 17}})
    fresh = _walk(control, layer, simulator, {0: {1: 17, 2: 20, 4: 11}})
    remembers = "a copy that begins again remembers something"
    assert_same(quiet, busy, remembers, where=slice(0, 5))  # so far they have only begun all together, for the second time
    assert_same(quiet, busy, "a copy changes because another one begins again", where=(slice(None), [0, 3, 5]))
    for copy, begun in ((1, 14), (2, 9), (4, 9)):
        since = {path: array[begun:, copy] for path, array in arrays_of(busy).items()}
        anew = {path: array[: 24 - begun, copy] for path, array in arrays_of(fresh).items()}
        assert_same(since, anew, remembers)


def _walk(control: Controller, layer: SafetyLayer, simulator: Simulator, begins: Mapping[int, Mapping[int, int]]) -> StepRecord:
    """Twenty-four rows of six copies. ``begins`` says before which row each copy starts again, and how far from the first."""
    bank = simulator.bank
    fallback = rule("idle") if layer.needs_fallback else None
    begins = {0: dict.fromkeys(range(6), 0) | dict(begins.get(0, {}))} | {t: c for t, c in begins.items() if t > 0}
    records: list[StepRecord] = []
    for t in range(24):
        if t in begins:
            copies, rows = np.array(list(begins[t])), np.array(list(begins[t].values()))
            scenario = copies % len(bank.ids)
            simulator.place(copies, Start(scenario=scenario, row=bank.first_row[scenario] + rows))
            control.reset(copies, 0)
            layer.reset(copies)
            if fallback is not None:
                fallback.reset(copies, 0)
        view = simulator.view()
        records.append(play_row(simulator, view, control.act(view), layer, fallback=fallback))
    return stack(records)


def check_oracle(oracle: Oracle) -> None:
    """Its plan covers every row and can be followed. An oracle may refuse, with a ValueError, what it cannot solve."""
    assert oracle.name
    solved = 0
    for bank in (community(scenarios=2), lone_battery()):
        try:
            plan = oracle.solve(bank)
        except ValueError:
            continue
        solved += 1
        _check_plan(plan, bank)
        run_episodes(simulate(bank), Witness(Follow(plan, oracle.name)), boxes())
    assert solved, "the oracle refuses even a home that only has a battery"


def _check_plan(plan: Plan, bank: ScenarioBank) -> None:
    shape = (*bank.series.load_kw.shape, 1 + len(bank.devices.kind))
    for name in ("power_kw", "stored_kwh"):
        assert getattr(plan, name).shape == shape, f"{name} has the shape {getattr(plan, name).shape}, not {shape}"
    assert plan.objective.shape == (len(bank.ids),)
    assert np.isfinite(plan.objective).all(), "the plan does not say what it costs"
    holds = np.concatenate([bank.batteries.capacity_kwh[..., None], bank.devices.capacity_kwh], -1)
    for g, rows in enumerate(map(slice, bank.first_row, bank.last_row)):
        stored = plan.stored_kwh[g, rows]
        assert np.isfinite(plan.power_kw[g, rows]).all(), "the plan has powers that are not finite"
        assert ((stored >= -WATT_HOUR) & (stored <= holds[g] + WATT_HOUR)).all(), "the plan stores what does not fit"
