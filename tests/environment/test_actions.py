"""The four forms of the action, by hand: which order comes out of the numbers, and which numbers give back that order."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Order, View
from energypilot.controllers.self_consumption import SelfConsumption
from energypilot.environment.actions import ActionSettings, action_codec
from energypilot.environment.types import ActionCodec
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import APPLIANCE, still_bank, with_devices, with_series, with_session
from tests.contracts.compare import arrays_of, assert_same
from tests.contracts.pieces import boxes, community, rule, simulate, started

FORMS = ("floor", "band", "power", "residual")


def codec(form: str, **rule: Any) -> ActionCodec:
    return action_codec(ActionSettings.from_raw({"form": form} | rule), ("car", "appliance"))


def a_view(*, export: float = 0.0) -> View:
    """A battery of 5 kW, a car plugged in that takes from 1.4 to 7 kW, and an appliance that is not there."""
    bank = with_devices(still_bank(), export_kw=np.array([[[export, 0.0]]]))
    return started(with_session(bank, first=24, rows=5, arrival=10.0, target=30.0)).view()


def said(order: Order) -> tuple[float, float, list[float]]:
    return order.battery_low_kw.item(), order.battery_high_kw.item(), order.device_kw[0, 0].tolist()


def numbers(*values: float) -> Floats:
    return np.array([[values]])


@pytest.mark.parametrize(
    ("form", "names", "units"),
    [
        ("floor", ("battery_floor", "car", "appliance"), (0, 1, 2)),
        ("band", ("battery_floor", "battery_room", "car", "appliance"), (0, 0, 1, 2)),
        ("power", ("battery_power", "car", "appliance"), (0, 1, 2)),
        ("residual", ("battery_floor_change", "car_change", "appliance_change"), (0, 1, 2)),
    ],
)
def test_every_number_has_a_name_and_a_unit(form: str, names: tuple[str, ...], units: tuple[int, ...]) -> None:
    assert (codec(form).names, codec(form).units) == (names, units)


@pytest.mark.parametrize(
    ("form", "said_by_the_policy", "low", "high", "car"),
    [
        pytest.param("floor", (-0.4, 0.0, 0.0), -2.0, 5.0, 3.5, id="floor: gives 2 kW at most, and half of the charger"),
        pytest.param("floor", (0.6, -1.0, 0.0), 3.0, 5.0, 0.0, id="floor: buys 3 kW on purpose"),
        pytest.param("band", (-0.4, 0.0, 1.0, 0.0), -2.0, 1.5, 7.0, id="band: half of the 7 kW above its floor"),
        pytest.param("band", (-0.4, 1.0, 1.0, 0.0), -2.0, 5.0, 7.0, id="band: with all the room it is a floor"),
        pytest.param("band", (-0.4, -1.0, 1.0, 0.0), -2.0, -2.0, 7.0, id="band: without room it is a power"),
        pytest.param("power", (-0.4, 0.2, 0.0), -2.0, -2.0, 4.2, id="power: 2 kW whatever the meter says"),
        # The rule leaves the battery free, and charges 5 kW: 20 kWh in the 5 rows of the stay, with a fifth lost.
        pytest.param("residual", (0.3, 0.1, 0.0), -5.0 + 3.0, 5.0, 5.0 + 0.7, id="residual: 3 of its 10 kW, and 0.7 of its 7"),
        pytest.param("residual", (-0.3, -0.3, 0.0), -5.0, 5.0, 5.0 - 2.1, id="residual: the floor was already the lowest"),
        pytest.param("residual", (1.0, 1.0, 0.0), 5.0, 5.0, 7.0, id="residual: from one end to the other"),
    ],
)
def test_an_order_by_hand(form: str, said_by_the_policy: tuple[float, ...], low: float, high: float, car: float) -> None:
    order = codec(form).decode(numbers(*said_by_the_policy), a_view())

    assert said(order) == (pytest.approx(low), pytest.approx(high), pytest.approx([car, 0.0]))
    assert order.trusted.all()


@pytest.mark.parametrize(
    ("number", "power"),
    [
        (-1.0, 0.0),
        (-0.81, 0.0),  # 0.665 kW is nearer to nothing than to 1.4
        (-0.79, 1.4),
        (-0.6, 1.4),
        (-0.5, 1.75),
        (1.0, 7.0),
        (3.0, 7.0),  # a policy with a normal distribution may ask for more than there is
    ],
)
def test_a_charger_starts_at_its_least_power_or_not_at_all(number: float, power: float) -> None:
    order = codec("floor").decode(numbers(0.0, number, 0.0), a_view())

    assert order.device_kw[0, 0, 0] == pytest.approx(power)


@pytest.mark.parametrize(("number", "power"), [(-1.0, -5.0), (0.0, 1.4), (-1 / 6, 0.0), (1.0, 7.0), (-0.5, -2.0)])
def test_a_car_that_can_feed_the_home_goes_from_giving_to_taking(number: float, power: float) -> None:
    order = codec("floor").decode(numbers(0.0, number, 0.0), a_view(export=5.0))

    assert order.device_kw[0, 0, 0] == pytest.approx(power)


def test_the_change_of_a_rule_does_not_leave_a_charger_under_its_least_power() -> None:
    view = a_view()
    five_kw = codec("residual")

    assert five_kw.decode(numbers(0.0, -4.0 / 7, 0.0), view).device_kw[0, 0, 0] == pytest.approx(1.4)  # one would be left
    assert five_kw.decode(numbers(0.0, -4.5 / 7, 0.0), view).device_kw[0, 0, 0] == 0.0  # half would be left


@pytest.mark.parametrize("form", FORMS)
def test_encode_undoes_decode(form: str) -> None:
    """With a car that is there, and with numbers that do not have to be rounded or cut."""
    form_of, view = codec(form), a_view(export=5.0)
    given = {
        "floor": numbers(-0.3, 0.5, 0.0),
        "band": numbers(-0.3, 0.4, 0.5, 0.0),
        "power": numbers(-0.3, 0.5, 0.0),
        "residual": numbers(0.3, 0.1, 0.0),
    }[form]

    order = form_of.decode(given, view)
    back = form_of.encode(order, view)
    here = [unit != 1 + APPLIANCE for unit in form_of.units]

    assert back[0, 0, here] == pytest.approx(given[0, 0, here])
    assert_same(form_of.decode(back, view), order, "the numbers that came back give another order", atol=1e-12)


def test_what_a_form_cannot_say_becomes_the_nearest_it_can() -> None:
    view = a_view()
    free = rule("self-consumption").act(view)
    narrow = replace(free, battery_low_kw=np.array([[1.0]]), battery_high_kw=np.array([[2.0]]))
    far = np.array([[50.0]])
    wild = replace(free, battery_low_kw=-far, battery_high_kw=far, device_kw=np.array([[[90.0, 0.0]]]))

    assert codec("floor").encode(narrow, view)[0, 0, 0] == pytest.approx(0.2)  # its ceiling is lost
    assert codec("power").encode(free, view)[0, 0, 0] == 0.0  # it does not follow the meter, so it stays still
    assert codec("power").encode(narrow, view)[0, 0, 0] == pytest.approx(0.2)
    assert codec("band").encode(wild, view)[0, 0, :3].tolist() == [-1.0, 1.0, 1.0]


def test_the_lowest_floor_is_self_consumption() -> None:
    view = a_view()
    free = rule("self-consumption").act(view)

    order = codec("floor").decode(numbers(-1.0, 0.0, 0.0), view)

    assert said(order)[:2] == said(free)[:2] == (-5.0, 5.0)


class Untouched:
    """A policy over a rule that never changes anything."""

    name = "untouched"
    causal = True

    def __init__(self, form: ActionCodec) -> None:
        self._form = form

    def reset(self, copies: Ints, seed: int) -> None:
        self._form.reset(copies, seed)

    def act(self, view: View) -> Order:
        return self._form.decode(np.zeros((*view.batteries.stored_kwh.shape, len(self._form.names))), view)


@pytest.mark.parametrize("name", ["idle", "self-consumption"])
def test_a_residual_of_zero_is_exactly_the_rule(name: str) -> None:
    bank = community(scenarios=3)

    alone = arrays_of(run_episodes(simulate(bank), rule(name), boxes()))
    corrected = arrays_of(run_episodes(simulate(bank), Untouched(codec("residual", rule={"name": name})), boxes()))

    assert len(alone) > 30
    for path in alone.keys() - {"decision_ms"}:
        assert np.array_equal(alone[path], corrected[path], equal_nan=True), path


def test_the_rule_under_a_residual_is_asked_once_a_row_and_begins_with_its_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[int] = []
    begun: list[tuple[list[int], int]] = []
    act = SelfConsumption.act

    def act_and_tell(self: SelfConsumption, view: View) -> Order:
        asked.append(int(view.row[0]))
        return act(self, view)

    def reset(self: SelfConsumption, copies: Ints, seed: int) -> None:
        begun.append((copies.tolist(), seed))

    monkeypatch.setattr(SelfConsumption, "act", act_and_tell)
    monkeypatch.setattr(SelfConsumption, "reset", reset)
    form = codec("residual")
    simulator = started(with_series(still_bank(), load_kw=1.0))

    form.reset(np.array([0]), 7)
    view = simulator.view()
    order = form.decode(numbers(0.0, 0.0, 0.0), view)
    form.encode(order, view)
    form.decode(numbers(0.1, 0.0, 0.0), view)
    simulator.advance(order, simulator.request(order))
    form.decode(numbers(0.0, 0.0, 0.0), simulator.view())

    assert asked == [24, 25]
    assert begun == [([0], 7)]


@pytest.mark.parametrize("form", FORMS)
def test_a_home_without_battery_or_charger_gives_finite_numbers(form: str) -> None:
    bank = still_bank()
    nothing = np.zeros((1, 1))
    bank = replace(bank, batteries=replace(bank.batteries, capacity_kwh=nothing, power_kw=nothing, start_kwh=nothing))
    bank = with_devices(bank, import_kw=np.zeros((1, 1, 2)))
    view, form_of = started(bank).view(), codec(form)

    order = form_of.decode(np.full((1, 1, len(form_of.names)), 0.5), view)

    assert said(order) == (0.0, 0.0, [0.0, 0.0])
    assert np.isfinite(form_of.encode(order, view)).all()
