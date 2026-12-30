"""The simulator, row by row and by hand. Every bank starts at row 24, after its first day of history."""

from dataclasses import replace
from math import inf, nan
from typing import Any

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Order
from energypilot.contracts.scenario import Faults, ScenarioBank
from energypilot.contracts.simulation import Simulator, Start
from energypilot.simulation.batch import BatchSimulator
from tests.contracts.banks import APPLIANCE, CAR, still_bank, with_batteries, with_devices, with_series, with_session
from tests.contracts.compare import arrays_of
from tests.contracts.doubles import NoForecast

BEFORE = ("battery_before_kwh", "battery_full_before_kwh", "device_before_kwh")


def simulator_of(bank: ScenarioBank) -> Simulator:
    """One copy for each scenario, at its first row."""
    copies = np.arange(len(bank.ids))
    simulator = BatchSimulator(bank, NoForecast(), copies.size)
    simulator.place(copies, Start(scenario=copies))
    return simulator


def order(low: Any = 0.0, high: Any = None, car: Any = 0.0, appliance: Any = 0.0) -> Order:
    """The same order for the only home of the only copy, unless the values are arrays [N, B]."""
    floor = np.atleast_2d(np.asarray(low, np.float64))
    ceiling = np.atleast_2d(np.asarray(low if high is None else high, np.float64))
    units = np.stack(np.broadcast_arrays(*(np.atleast_2d(np.asarray(x, np.float64)) for x in (car, appliance))), -1)
    return Order(battery_low_kw=floor, battery_high_kw=ceiling, device_kw=units, trusted=np.ones(floor.shape[0], np.bool_))


def powers(battery: float = 0.0, car: float = 0.0, appliance: float = 0.0) -> Floats:
    return np.array([[[battery, car, appliance]]])


def test_a_row_by_hand() -> None:
    bank = with_session(with_series(still_bank(), load_kw=2.0, pv_kw=0.5), first=24, rows=5, arrival=10.0, target=30.0)
    simulator = simulator_of(bank)

    flows = simulator.advance(order(), powers(battery=-1.0, car=4.0))

    assert flows.unit_kw.tolist() == [[[-1.0, 4.0, 0.0]]]
    assert flows.net_kw.item() == 2.0 - 0.5 - 1.0 + 4.0
    assert flows.battery_kwh.item() == pytest.approx(5.0 - 1.0 / 0.9)
    assert flows.device_kwh[0, 0].tolist() == pytest.approx([10.0 + 0.8 * 4.0, 0.0])
    assert (flows.row.item(), simulator.state.row.item()) == (24, 25)
    assert simulator.state.net_kw.item() == simulator.state.peak_kw.item() == 4.5


def test_the_battery_loses_charge_and_capacity_with_the_rate_of_its_bank() -> None:
    bank = with_batteries(still_bank(step_hours=0.25), self_discharge_per_hour=0.02, capacity_loss=0.01)
    simulator = simulator_of(bank)

    flows = simulator.advance(order(), powers(battery=2.0))

    assert flows.battery_kwh.item() == pytest.approx(5.0 * 0.98**0.25 + 0.9 * 0.5)
    assert flows.battery_full_kwh.item() == pytest.approx(10.0 - 0.01 * 0.5 / 2)


def numbered() -> ScenarioBank:
    """No two series have the same numbers, and each row has its own."""
    rows = np.arange(72.0)
    return with_series(
        still_bank(),
        load_kw=rows[:, None],
        pv_kw=100 + rows[:, None],
        outdoor_c=200 + rows,
        co2_kg=300 + rows,
        buy=400 + rows,
        sell=500 + rows,
        home_import_kw=600 + rows[:, None],
        community_import_kw=700 + rows,
        home_export_kw=800 + rows[:, None],
        community_export_kw=900 + rows,
    )


def test_what_is_written_of_a_row_is_what_there_was_in_it() -> None:
    flows = simulator_of(numbered()).advance(order(), powers())

    assert flows.row.item() == 24
    assert (flows.load_kw.item(), flows.pv_kw.item(), flows.co2_kg.item()) == (24.0, 124.0, 324.0)
    assert (flows.buy.item(), flows.sell.item()) == (424.0, 524.0)
    assert (flows.home_import_kw.item(), flows.community_import_kw.item()) == (624.0, 724.0)


def test_what_a_control_sees_is_measured_in_the_previous_row() -> None:
    bank = numbered()
    bank = replace(bank, peak_price=np.array([4.81]), peak_floor_kw=np.array([2.5]), peak_share=np.array([0.2]))
    # At 1 of its 5 kW this battery keeps 0.9 x 0.9 of each kWh; at full power, 0.8 x 0.9.
    curve = np.array([[0.0, 0.2, 1.0], [1.0, 0.9, 0.8]])
    bank = with_batteries(
        bank, efficiency_curve=curve, efficiency_scale=np.array([[0.9]]), wear_price=np.array([[0.07]]), capacity_loss=0.2
    )
    simulator = simulator_of(bank)
    simulator.place(np.array([0]), Start(scenario=np.array([0]), peak_kw=np.array([[3.2]])))
    simulator.advance(order(), powers(battery=1.0))

    view = simulator.view()

    assert (view.row.item(), view.hour_of_day.item(), view.day_of_week.item(), view.day_of_year.item()) == (25, 1.0, 1, 2)
    assert [view.last_load_kw.item(), view.last_pv_kw.item(), view.last_outdoor_c.item(), view.last_co2_kg.item()] == [
        24.0,
        124.0,
        224.0,
        324.0,
    ]
    assert (view.last_net_kw.item(), view.peak_kw.item()) == (24.0 - 124.0 + 1.0, 3.2)
    assert (view.buy.item(), view.sell.item()) == (425.0, 525.0)
    assert (view.home_import_kw.item(), view.community_import_kw.item()) == (625.0, 725.0)
    assert (view.home_export_kw.item(), view.community_export_kw.item()) == (825.0, 925.0)
    assert (view.peak_price.item(), view.peak_floor_kw.item(), view.peak_share.item()) == (4.81, 2.5, 0.2)
    assert view.period_rows_left.item() == 47
    battery = view.batteries
    assert (battery.stored_kwh.item(), battery.floor_kwh.item(), battery.full_kwh.item()) == pytest.approx((5.9, 1.0, 9.9))
    assert (battery.power_kw.item(), battery.efficiency.item(), battery.wear_price.item()) == pytest.approx((5.0, 0.72, 0.07))


def test_a_control_sees_what_each_device_is_and_what_was_declared() -> None:
    bank = with_devices(still_bank(), export_kw=np.array([[[3.0, 0.5]]]), efficiency=np.array([[[0.8, 0.9]]]))
    bank = with_session(bank, first=24, rows=5, declared=6, arrival=10.0, target=30.0)

    devices = simulator_of(bank).view().devices

    assert devices.plugged.tolist() == [[[True, False]]]
    assert devices.rows_left.tolist() == [[[6, 0]]]
    assert (devices.stored_kwh.tolist(), devices.target_kwh.tolist()) == ([[[10.0, 0.0]]], [[[30.0, 0.0]]])
    assert (devices.capacity_kwh.tolist(), devices.efficiency.tolist()) == ([[[40.0, 2.0]]], [[[0.8, 0.9]]])
    assert (devices.import_kw.tolist(), devices.export_kw.tolist()) == ([[[7.0, 2.0]]], [[[3.0, 0.5]]])
    assert devices.least_kw.tolist() == [[[1.4, 0.0]]]


def test_a_view_does_not_change_when_the_simulator_goes_on() -> None:
    """A control may keep what it saw, to learn from it later."""
    bank = with_session(with_series(still_bank(), load_kw=2.0), first=24, rows=5, arrival=10.0, target=30.0)
    simulator = simulator_of(with_batteries(bank, capacity_loss=0.01))
    seen = arrays_of(simulator.view())
    before = {name: array.copy() for name, array in seen.items()}

    simulator.advance(order(), powers(battery=2.0, car=4.0))

    assert [name for name in seen if not np.array_equal(seen[name], before[name])] == []


def test_a_control_can_ask_for_what_the_meters_told_before() -> None:
    simulator = simulator_of(numbered())
    simulator.advance(order(), powers())
    view = simulator.view()
    simulator.advance(order(), powers())  # the view goes on speaking of its row

    assert view.history is not None
    load, sun = view.history(3)

    assert load.tolist() == [[[22.0, 23.0, 24.0]]]
    assert sun.tolist() == [[[122.0, 123.0, 124.0]]]
    with pytest.raises(ValueError, match="does not keep 26 rows"):
        view.history(26)


@pytest.mark.parametrize(
    ("load", "sun", "low", "high", "car", "battery"),
    [
        pytest.param(2.0, 0.0, -5.0, 5.0, 0.0, -2.0, id="covers the demand"),
        pytest.param(1.0, 4.0, -5.0, 5.0, 0.0, 3.0, id="stores what is left over"),
        pytest.param(2.0, 0.0, 0.0, 5.0, 0.0, 0.0, id="a floor at zero keeps the energy"),
        pytest.param(2.0, 0.0, 1.5, 5.0, 0.0, 1.5, id="a positive floor buys on purpose"),
        pytest.param(1.0, 4.0, -5.0, 0.0, 0.0, 0.0, id="a ceiling at zero lets the sun go to the grid"),
        pytest.param(1.0, 0.0, -5.0, 5.0, 2.0, -3.0, id="feeds the car too"),
        pytest.param(9.0, 0.0, -inf, inf, 0.0, -3.6, id="as far as the battery can, with no bounds"),
        pytest.param(0.0, 0.0, 3.0, 1.0, 0.0, 1.0, id="the ceiling wins over a floor above it"),
        pytest.param(2.0, 0.0, nan, 5.0, 0.0, 0.0, id="an order that is not a number moves nothing"),
        pytest.param(2.0, 0.0, -5.0, nan, 0.0, 0.0, id="nor does half of it"),
    ],
)
def test_the_inverter_follows_the_meter_between_two_powers(
    load: float, sun: float, low: float, high: float, car: float, battery: float
) -> None:
    bank = with_session(with_series(still_bank(), load_kw=load, pv_kw=sun), first=24, rows=5, arrival=10.0, target=30.0)

    requested = simulator_of(bank).request(order(low, high, car=car))

    assert requested[0, 0].tolist() == pytest.approx([battery, car, 0.0])


@pytest.mark.parametrize(
    ("stored", "load", "sun", "low", "high", "battery"),
    [
        pytest.param(10.0, 9.0, 0.0, -inf, inf, -5.0, id="never gives more than its power"),
        pytest.param(5.0, 9.0, 0.0, -5.0, 5.0, -3.6, id="four kWh above the reserve give 3.6"),
        pytest.param(1.0, 9.0, 0.0, -5.0, 5.0, 0.0, id="at the reserve it gives nothing"),
        pytest.param(1.0, 0.0, 0.0, -5.0, -5.0, 0.0, id="not even if it is told to"),
        pytest.param(9.1, 0.0, 4.0, -5.0, 5.0, 1.0, id="the 0.9 kWh left take 1 of the 4 of the sun"),
        pytest.param(10.0, 0.0, 4.0, -5.0, 5.0, 0.0, id="when full it lets the sun go to the grid"),
        pytest.param(10.0, 0.0, 0.0, 4.0, 4.0, 4.0, id="a charge on purpose counts whole, even if it does not fit"),
        pytest.param(10.0, 0.0, 0.0, inf, inf, 5.0, id="but never above its power"),
    ],
)
def test_the_battery_follows_the_meter_only_as_far_as_it_can(
    stored: float, load: float, sun: float, low: float, high: float, battery: float
) -> None:
    bank = with_batteries(with_series(still_bank(), load_kw=load, pv_kw=sun), start_kwh=np.array([[stored]]))

    assert simulator_of(bank).request(order(low, high))[0, 0].tolist() == pytest.approx([battery, 0.0, 0.0])


@pytest.mark.parametrize(
    ("asked", "requested"),
    [(3.0, 3.0), (99.0, 7.0), (inf, 7.0), (-inf, -2.0), (nan, 0.0), (1.3, 0.0), (1.4, 1.4), (-1.0, -1.0)],
)
def test_a_charger_only_asks_for_what_its_equipment_can_do(asked: float, requested: float) -> None:
    bank = with_devices(still_bank(), export_kw=np.array([[[2.0, 0.0]]]))
    simulator = simulator_of(with_session(bank, first=24, rows=5, arrival=10.0, target=30.0))

    # The battery follows the meter, so it sees the power of the charger and not the number in the order.
    battery = max(-requested, -3.6)
    assert simulator.request(order(-5.0, 5.0, car=asked))[0, 0].tolist() == pytest.approx([battery, requested, 0.0])


@pytest.mark.parametrize(
    ("stored", "asked", "car"),
    [
        pytest.param(37.6, 7.0, 3.0, id="only 2.4 kWh fit"),
        pytest.param(39.5, 7.0, 0.0, id="half a kWh would need less than the least power"),
        pytest.param(40.0, 7.0, 0.0, id="when full it takes nothing"),
        pytest.param(1.0, -2.0, -0.8, id="its only kWh gives back 0.8"),
        pytest.param(0.0, -2.0, 0.0, id="when empty it gives nothing back"),
    ],
)
def test_the_battery_never_feeds_a_charge_that_does_not_happen(stored: float, asked: float, car: float) -> None:
    bank = with_devices(with_series(still_bank(), load_kw=1.0), export_kw=np.array([[[2.0, 0.0]]]))
    bank = with_batteries(bank, start_kwh=np.array([[10.0]]))
    simulator = simulator_of(with_session(bank, first=24, rows=5, arrival=stored, target=40.0))
    follow_the_meter = order(-5.0, 5.0, car=asked)

    requested = simulator.request(follow_the_meter)
    flows = simulator.advance(follow_the_meter, requested)

    assert requested[0, 0].tolist() == pytest.approx([-1.0 - car, car, 0.0])
    assert flows.unit_kw.tolist() == requested.tolist()
    assert flows.net_kw.item() == pytest.approx(0.0)  # nothing is bought or sold


def test_an_absent_device_asks_for_nothing() -> None:
    simulator = simulator_of(still_bank())

    assert simulator.request(order(-5.0, 5.0, car=7.0, appliance=1.0)).tolist() == [[[0.0, 0.0, 0.0]]]


def test_asking_does_not_change_the_state() -> None:
    simulator = simulator_of(with_series(still_bank(), load_kw=2.0))

    first = simulator.request(order(-5.0, 5.0))

    assert simulator.request(order(-5.0, 5.0)).tolist() == first.tolist()
    assert (simulator.state.row.item(), simulator.state.battery_kwh.item()) == (24, 5.0)


def test_limits_of_homes_and_community_leave_room_for_the_demand() -> None:
    load, sun = np.array([2.0, 7.0]), np.array([0.5, 0.0])
    bank = with_series(
        still_bank(homes=2), load_kw=load, pv_kw=sun, home_import_kw=5.75, community_import_kw=14.0, community_export_kw=3.0
    )

    limits = simulator_of(bank).limits()

    assert limits.home_high_kw.tolist() == [[5.75 - 1.5, 5.75 - 7.0]]  # the second home exceeds it by itself
    assert limits.home_low_kw.tolist() == [[-inf, -inf]]
    assert limits.community_high_kw.tolist() == [14.0 - 8.5]
    assert limits.community_low_kw.tolist() == [-3.0 - 8.5]


@pytest.mark.parametrize(
    ("stored", "low", "high"),
    [
        pytest.param(5.0, -3.6, 5.0, id="four kWh above the reserve give 3.6"),
        pytest.param(9.1, -5.0, 1.0, id="the 0.9 kWh left take 1"),
        pytest.param(1.0, 0.0, 5.0, id="at the reserve nothing leaves"),
        pytest.param(10.0, -5.0, 0.0, id="when full nothing enters"),
    ],
)
def test_limits_of_the_battery_by_hand(stored: float, low: float, high: float) -> None:
    simulator = simulator_of(with_batteries(still_bank(), start_kwh=np.array([[stored]])))

    limits = simulator.limits()

    assert (limits.unit_low_kw[0, 0, 0], limits.unit_high_kw[0, 0, 0]) == pytest.approx((low, high))


@pytest.mark.parametrize(
    ("arrival", "target", "stay", "low", "high", "deadline"),
    [
        # What is asked for minus the 5.6 kWh of every later row is the energy that has to enter now.
        pytest.param(20.0, 30.0, 2, 0.0, 7.0, 5.5, id="4.4 kWh now and 5.6 later"),
        pytest.param(20.0, 26.0, 2, 0.0, 7.0, 1.4, id="0.4 kWh now need the least power"),
        pytest.param(20.0, 30.0, 5, 0.0, 7.0, 0.0, id="there is time"),
        pytest.param(20.0, 39.0, 2, 0.0, 7.0, 7.0, id="flat out is not enough"),
        pytest.param(37.6, 40.0, 1, 0.0, 3.0, 3.0, id="only 2.4 kWh fit"),
        pytest.param(39.0, 40.0, 1, 0.0, 0.0, 0.0, id="a kWh would need less than the least power"),
    ],
)
def test_limits_of_a_car_by_hand(arrival: float, target: float, stay: int, low: float, high: float, deadline: float) -> None:
    simulator = simulator_of(with_session(still_bank(), first=24, rows=stay, arrival=arrival, target=target))

    limits = simulator.limits()

    assert limits.unit_low_kw[0, 0, 1 + CAR] == pytest.approx(low)
    assert limits.unit_high_kw[0, 0, 1 + CAR] == pytest.approx(high)
    assert limits.deadline_low_kw[0, 0, CAR] == pytest.approx(deadline)


def test_a_car_that_can_give_energy_back_keeps_what_it_needs_to_leave_on_time() -> None:
    bank = with_devices(still_bank(), export_kw=np.array([[[5.0, 0.0]]]))
    simulator = simulator_of(with_session(bank, first=24, rows=3, arrival=20.0, target=30.0))

    limits = simulator.limits()

    # Two more rows can bring 11.2 kWh, so 1.2 of the 20 may leave: a fifth of it is lost on the way.
    assert limits.unit_low_kw[0, 0, 1 + CAR] == -5.0
    assert limits.deadline_low_kw[0, 0, CAR] == pytest.approx(-1.2 * 0.8)


def test_the_deadline_uses_the_departure_that_was_declared() -> None:
    bank = with_session(still_bank(), first=24, rows=1, declared=2, arrival=20.0, target=30.0)

    assert simulator_of(bank).limits().deadline_low_kw[0, 0, CAR] == pytest.approx(5.5)


def test_a_rounding_error_does_not_leave_a_car_almost_full() -> None:
    """It has room for exactly the least power of its charger."""
    simulator = simulator_of(with_session(still_bank(), first=24, rows=5, arrival=40 - 0.8 * 1.4, target=40.0))

    assert simulator.limits().unit_high_kw[0, 0, 1 + CAR] == pytest.approx(1.4)


def test_an_absent_device_has_no_room() -> None:
    limits = simulator_of(still_bank()).limits()

    assert limits.unit_low_kw[0, 0, 1:].tolist() == limits.unit_high_kw[0, 0, 1:].tolist() == [0.0, 0.0]
    assert limits.deadline_low_kw.tolist() == [[[0.0, 0.0]]]


def test_a_row_says_what_every_unit_held_when_it_began() -> None:
    bank = with_session(with_batteries(still_bank(), capacity_loss=0.01), first=25, rows=2, arrival=12.0, target=20.0)
    simulator = simulator_of(with_session(bank, first=27, rows=3, arrival=9.0, target=20.0))

    rows = [simulator.advance(order(), powers(battery=-1.0, car=5.0)) for _ in range(4)]
    battery, full, car = ([getattr(row, name) for row in rows] for name in BEFORE)

    assert np.ravel(battery).tolist() == pytest.approx([5.0, *(row.battery_kwh.item() for row in rows[:-1])])
    assert np.ravel(full).tolist() == [10.0, *(row.battery_full_kwh.item() for row in rows[:-1])]
    assert np.stack(car)[:, 0, 0, CAR].tolist() == pytest.approx([0.0, 12.0, 16.0, 9.0])  # with what each car brings


def test_a_car_brings_its_energy_and_takes_it_away() -> None:
    bank = with_session(still_bank(), first=25, rows=2, arrival=12.0, target=20.0)
    bank = with_session(bank, first=27, rows=3, arrival=9.0, target=20.0)
    simulator = simulator_of(bank)

    seen: list[tuple[bool, float]] = []
    for _ in range(4):
        view = simulator.view()
        seen.append((bool(view.devices.plugged[0, 0, CAR]), float(view.devices.stored_kwh[0, 0, CAR])))
        simulator.advance(order(), powers(car=5.0))

    assert seen == [(False, 0.0), (True, 12.0), (True, 16.0), (True, 9.0)]


def test_after_leaving_a_device_holds_nothing() -> None:
    simulator = simulator_of(with_session(still_bank(), first=24, rows=1, arrival=12.0, target=12.0))

    flows = simulator.advance(order(), powers())

    assert flows.device_kwh[0, 0, CAR] == 12.0
    assert simulator.view().devices.stored_kwh[0, 0, CAR] == 0.0


def test_only_the_energy_within_reach_is_missing_at_departure() -> None:
    bank = with_session(still_bank(), first=24, rows=2, arrival=10.0, target=25.0, reachable=21.2)
    simulator = simulator_of(bank)

    first = simulator.advance(order(), powers(car=5.0))
    last = simulator.advance(order(), powers(car=5.0))

    assert (first.departed.any(), first.missing_kwh.any(), first.impossible_kwh.any()) == (False, False, False)
    assert last.departed.tolist() == [[[True, False]]]
    assert last.missing_kwh[0, 0].tolist() == pytest.approx([21.2 - 18.0, 0.0])
    assert last.impossible_kwh[0, 0].tolist() == pytest.approx([25.0 - 21.2, 0.0])


def test_during_a_cut_nothing_is_bought_or_sold() -> None:
    down = np.array([[[row not in (24, 25)] for row in range(72)]])
    load = np.where(np.arange(72) == 24, 2.0, 0.0)[:, None]
    simulator = simulator_of(with_series(still_bank(), load_kw=load, pv_kw=0.5, grid_up=down))

    short, spare = simulator.advance(order(), powers(battery=-1.0)), simulator.advance(order(), powers())

    assert (short.net_kw.item(), short.unserved_kwh.item()) == (0.0, 0.5)
    assert (spare.net_kw.item(), spare.unserved_kwh.item()) == (0.0, 0.0)


def test_a_copy_placed_after_a_cut_sees_the_same_as_one_that_was_there() -> None:
    up = np.ones((72, 1), np.bool_)
    up[25] = False
    simulator = simulator_of(with_series(still_bank(), load_kw=3.0, grid_up=up))
    simulator.place(np.array([0]), Start(scenario=np.array([0]), row=np.array([25])))
    simulator.advance(order(), powers())
    was_there = simulator.view().last_net_kw.item()

    simulator.place(np.array([0]), Start(scenario=np.array([0]), row=np.array([26])))

    assert simulator.view().last_net_kw.item() == was_there == 0.0


def test_the_peak_starts_again_with_the_billing_period() -> None:
    load = np.zeros((72, 1))
    load[24:28, 0] = [3.0, 1.0, 2.0, 1.0]
    left = np.arange(72)[::-1] + 1
    left[24:26] = [2, 1]
    simulator = simulator_of(with_series(still_bank(), load_kw=load, period_rows_left=left))

    trace = [simulator.advance(order(), powers()) for _ in range(4)]
    seen = [(flows.peak_before_kw.item(), flows.net_before_kw.item()) for flows in trace]

    assert seen == [(0.0, 0.0), (3.0, 3.0), (0.0, 1.0), (2.0, 2.0)]


def test_a_copy_can_begin_anywhere_with_any_battery_and_peak() -> None:
    bank = with_series(still_bank(scenarios=2, homes=2), load_kw=np.arange(72.0)[:, None], pv_kw=1.0)
    simulator = BatchSimulator(bank, NoForecast(), 3)
    simulator.place(np.arange(3), Start(scenario=np.array([0, 1, 0])))

    start = Start(scenario=np.array([1]), row=np.array([30]), battery_kwh=np.array([[2.0, 8.0]]), peak_kw=np.array([[4.0, 5.0]]))
    simulator.place(np.array([1]), start)

    state = simulator.state
    assert (state.scenario.tolist(), state.row.tolist()) == ([0, 1, 0], [24, 30, 24])
    assert state.battery_kwh.tolist() == [[5.0, 5.0], [2.0, 8.0], [5.0, 5.0]]
    assert state.battery_full_kwh.tolist() == [[10.0, 10.0]] * 3
    assert state.peak_kw.tolist() == [[0.0, 0.0], [4.0, 5.0], [0.0, 0.0]]
    assert state.net_kw.tolist() == [[22.0, 22.0], [28.0, 28.0], [22.0, 22.0]]  # demand minus sun of the row before


def test_a_car_already_plugged_in_has_been_charging_since_it_came() -> None:
    """The energy it brought is far behind; without this, a window that begins at midnight would find it empty."""
    bank = with_session(still_bank(), first=24, rows=10, arrival=10.0, target=20.0)
    simulator = BatchSimulator(bank, NoForecast(), 3)
    simulator.place(np.arange(3), Start(scenario=np.zeros(3, np.int64), row=np.array([24, 25, 30])))

    # Flat out it takes 5.6 kWh an hour, and stops at the 20 that were asked for.
    assert simulator.state.device_kwh[:, 0, CAR].tolist() == pytest.approx([10.0, 15.6, 20.0])
    assert simulator.state.device_kwh[:, 0, APPLIANCE].tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("row", [-1, 23, 48])
def test_a_copy_cannot_begin_outside_its_scenario(row: int) -> None:
    simulator = BatchSimulator(still_bank(), NoForecast(), 1)

    with pytest.raises(ValueError, match="row"):
        simulator.place(np.array([0]), Start(scenario=np.array([0]), row=np.array([row])))


def test_a_copy_whose_scenario_is_over_waits_for_the_rest() -> None:
    bank = with_series(still_bank(scenarios=2), load_kw=1.0)
    simulator = simulator_of(replace(bank, last_row=np.array([25, 48])))
    ask = np.full((2, 1, 3), [1.0, 0.0, 0.0])

    first, second = simulator.advance(order(), ask), simulator.advance(order(), ask)

    assert (first.live.tolist(), second.live.tolist()) == ([True, True], [False, True])
    assert second.unit_kw[:, 0, 0].tolist() == [0.0, 1.0]
    assert simulator.state.row.tolist() == [25, 26]
    assert simulator.state.battery_kwh[:, 0].tolist() == pytest.approx([5.9, 6.8])


def test_a_power_that_is_not_a_number_never_reaches_the_physics() -> None:
    with pytest.raises(ValueError, match="not a number"):
        simulator_of(still_bank()).advance(order(), powers(battery=nan))


def test_a_bank_has_to_say_with_how_much_energy_every_device_comes() -> None:
    bank = with_session(still_bank(), first=30, rows=2, arrival=12.0, target=20.0)
    bank = with_session(bank, first=32, rows=2, arrival=nan, target=20.0)  # right after the other one left

    with pytest.raises(ValueError, match="energy"):
        BatchSimulator(bank, NoForecast(), 1)


def test_faults_are_refused_until_the_simulator_knows_them() -> None:
    bank = still_bank()
    no, rows = np.zeros((1, 72, 1), np.bool_), np.zeros((1, 72, 1), np.int64)
    faults = Faults(meter_lost=no, meter_frozen=no, order_held=no, order_delay=rows, battery_out=no, price_bias=np.ones((1, 72)))

    with pytest.raises(ValueError, match="faults"):
        BatchSimulator(replace(bank, faults=faults), NoForecast(), 1)
