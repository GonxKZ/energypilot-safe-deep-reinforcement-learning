"""The check of the controls catches the ones that see the future, mix the copies or give orders that make no sense."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Order, Plan, View
from energypilot.contracts.scenario import ScenarioBank
from energypilot.controllers.idle import Idle
from tests.contracts.check_controls import check_controller, check_oracle
from tests.contracts.doubles import Replay


class Planner(Idle):
    """Charges the battery if the day to come has more sun than demand, and discharges it otherwise."""

    def act(self, view: View) -> Order:
        ahead = view.outlook(24)
        power = np.clip((ahead.pv_kw - ahead.load_kw).mean(-1), -1, 1)
        return replace(super().act(view), battery_low_kw=power, battery_high_kw=power)


def test_a_causal_control_that_looks_at_the_real_future_is_caught() -> None:
    check_controller(Planner())  # with a forecast that only knows the past
    with pytest.raises(AssertionError, match="a causal control changes its order with what has not happened yet"):
        check_controller(Planner(), forecaster="perfect")


def test_a_control_that_ignores_the_forecast_and_one_that_admits_to_know_the_future_are_fine() -> None:
    class Bound(Planner):
        causal = False

    check_controller(Idle(), forecaster="perfect")
    check_controller(Bound(), forecaster="perfect")


class Counting(Idle):
    """Moves the battery more with every row that a copy lives."""

    def __init__(self) -> None:
        self._rows = np.zeros(0)

    def reset(self, copies: Ints, seed: int) -> None:
        if copies.max() >= self._rows.size:  # the first call names every copy
            self._rows = np.zeros(copies.max() + 1)
        self.forget(copies)

    def forget(self, copies: Ints) -> None:
        self._rows[copies] = 0

    def act(self, view: View) -> Order:
        lived = self._rows[: view.row.size]
        lived += 1
        power = np.broadcast_to(0.1 * lived[:, None], view.batteries.stored_kwh.shape).copy()
        return replace(super().act(view), battery_low_kw=power, battery_high_kw=power)


def test_a_control_may_remember_if_every_copy_has_its_own_memory() -> None:
    check_controller(Counting())


FORGETS: list[tuple[Callable[[Floats, Ints], object], str]] = [
    (lambda rows, copies: rows.fill(0), "a copy changes because another one begins again"),
    (lambda rows, copies: None, "a copy that begins again remembers something"),
]


@pytest.mark.parametrize(("forget", "message"), FORGETS)
def test_a_memory_that_is_shared_or_never_erased_is_caught(forget: Callable[[Floats, Ints], object], message: str) -> None:
    class Leaky(Counting):
        def forget(self, copies: Ints) -> None:
            forget(self._rows, copies)

    with pytest.raises(AssertionError, match=message):
        check_controller(Leaky())


ODD_ORDERS: list[tuple[Callable[[Order], Order], str]] = [
    (lambda order: replace(order, device_kw=order.device_kw * np.nan), "device_kw has values that are not finite"),
    (lambda order: replace(order, device_kw=order.device_kw[..., :1]), "device_kw has the shape"),
    (lambda order: replace(order, battery_low_kw=order.battery_high_kw + 1), "the floor of the battery is above"),
    (lambda order: replace(order, trusted=order.trusted * 1.0), "trusted is float64"),
]


@pytest.mark.parametrize(("change", "message"), ODD_ORDERS)
def test_an_order_that_makes_no_sense_is_caught(change: Callable[[Order], Order], message: str) -> None:
    class Odd(Idle):
        def act(self, view: View) -> Order:
            return change(super().act(view))

    with pytest.raises(AssertionError, match=message):
        check_controller(Odd())


def test_a_control_that_writes_on_what_it_is_shown_is_caught() -> None:
    class Careless(Idle):
        def act(self, view: View) -> Order:
            view.devices.target_kwh[:] = 0.0
            return super().act(view)

    with pytest.raises(AssertionError, match="the control changes the view it is given"):
        check_controller(Careless())


def test_a_bound_may_refuse_what_it_cannot_solve_but_not_everything() -> None:
    class Narrow(Replay):
        def solve(self, bank: ScenarioBank) -> Plan:
            if bank.devices.plugged.any():
                raise ValueError("only homes without devices")
            return super().solve(bank)

    class Useless(Replay):
        def solve(self, bank: ScenarioBank) -> Plan:
            raise ValueError("no")

    check_oracle(Replay())
    check_oracle(Narrow())
    with pytest.raises(AssertionError, match="refuses even a home that only has a battery"):
        check_oracle(Useless())


ODD_PLANS: list[tuple[Callable[[Plan], Plan], str]] = [
    (lambda plan: replace(plan, power_kw=np.where(plan.power_kw == 0, np.nan, plan.power_kw)), "powers that are not finite"),
    (lambda plan: replace(plan, stored_kwh=9 * plan.stored_kwh), "the plan stores what does not fit"),
    (lambda plan: replace(plan, stored_kwh=plan.stored_kwh[..., 0]), "stored_kwh has the shape"),
    (lambda plan: replace(plan, objective=plan.objective * np.nan), "the plan does not say what it costs"),
]


@pytest.mark.parametrize(("change", "message"), ODD_PLANS)
def test_a_plan_that_nobody_could_follow_is_caught(change: Callable[[Plan], Plan], message: str) -> None:
    class Odd(Replay):
        def solve(self, bank: ScenarioBank) -> Plan:
            return change(super().solve(bank))

    with pytest.raises(AssertionError, match=message):
        check_oracle(Odd())
