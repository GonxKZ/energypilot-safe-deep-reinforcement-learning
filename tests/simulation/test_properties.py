"""What has to be true of any battery, car, demand and order. Hypothesis looks for the case that breaks it."""

from dataclasses import replace
from math import inf, nan, nextafter

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Order
from energypilot.contracts.simulation import Simulator, Start
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.kernel import ROUNDING_KW
from tests.contracts.banks import APPLIANCE, CAR, still_bank, with_batteries, with_devices, with_series, with_session
from tests.contracts.doubles import NoForecast

MILLIWATT, TENTH_OF_WATT = 1e-6, 1e-4  # in kW
ANY_POWER = st.floats(-50, 50) | st.sampled_from([nan, inf, -inf])


@st.composite
def communities(draw: st.DrawFn) -> Simulator:
    """A home in the middle of its day, with a battery, a car and an appliance in any state."""

    def between(low: float, high: float) -> float:
        return draw(st.floats(low, high))

    bank = still_bank(step_hours=draw(st.sampled_from([1.0, 0.25])))
    bank = with_series(bank, load_kw=between(0, 9), pv_kw=between(0, 6), home_import_kw=5.75, community_import_kw=14.0)
    capacity = between(3, 14)
    bank = with_batteries(
        bank,
        capacity_kwh=np.array([[capacity]]),
        power_kw=np.array([[between(2, 8)]]),
        efficiency_scale=np.array([[between(0.9, 1.05)]]),
        usable_fraction=between(0.8, 1),
        self_discharge_per_hour=between(0, 0.01),
        capacity_loss=between(0, 1e-3),
        efficiency_curve=np.array([[0.0, 0.3, 0.7, 0.8, 1.0], [0.83, 0.87, 0.9, 0.9, 0.85]]),
        charge_curve=np.array([[0.0, 0.8, 1.0], [1.0, 1.0, 0.2]]),
    )
    bank = with_devices(
        bank,
        capacity_kwh=np.array([[[between(20, 90), between(0.5, 3)]]]),
        import_kw=np.array([[[between(1.4, 11), between(0.2, 2.5)]]]),
        export_kw=np.array([[[draw(st.sampled_from([0.0, 5.0])), 0.0]]]),
        efficiency=np.array([[[between(0.8, 1), 1.0]]]),
    )
    for device in (CAR, APPLIANCE):
        if draw(st.booleans()):
            held, target = sorted(draw(st.tuples(st.floats(0, 1), st.floats(0, 1))))
            size = bank.devices.capacity_kwh.item(0, 0, device)
            bank = with_session(
                bank,
                where=(0, 0, device),
                first=int(bank.first_row[0]),
                rows=draw(st.integers(1, 12)),
                arrival=held * size,
                target=target * size,
            )
    simulator = BatchSimulator(bank, NoForecast(), 1)
    simulator.place(np.array([0]), Start(scenario=np.array([0])))
    full = capacity * between(0.8, 1)
    simulator.state.battery_full_kwh[:] = full
    simulator.state.battery_kwh[:] = full * between(0, 1)
    return simulator


@st.composite
def orders(draw: st.DrawFn) -> Order:
    low, high, car, appliance = (draw(ANY_POWER) for _ in range(4))
    return Order(
        battery_low_kw=np.array([[low]]),
        battery_high_kw=np.array([[high]]),
        device_kw=np.array([[[car, appliance]]]),
        trusted=np.array([True]),
    )


NOTHING = Order(
    battery_low_kw=np.zeros((1, 1)), battery_high_kw=np.zeros((1, 1)), device_kw=np.zeros((1, 1, 2)), trusted=np.ones(1, np.bool_)
)


@given(communities(), orders())
def test_whatever_is_asked_the_powers_of_a_home_add_up_to_its_meter(simulator: Simulator, order: Order) -> None:
    flows = simulator.advance(order, simulator.request(order))

    balance = flows.load_kw - flows.pv_kw + flows.unit_kw.sum(-1)
    assert np.abs(flows.net_kw - balance).max() <= 1e-9
    assert np.isfinite(flows.unit_kw).all()


@given(communities(), orders())
def test_no_order_makes_a_unit_ask_for_more_than_its_rated_power(simulator: Simulator, order: Order) -> None:
    requested, bank = simulator.request(order), simulator.bank

    assert np.isfinite(requested).all()
    assert (np.abs(requested[..., 0]) <= bank.batteries.power_kw).all()
    assert (requested[..., 1:] <= bank.devices.import_kw).all()
    assert (requested[..., 1:] >= -bank.devices.export_kw).all()


@given(communities(), orders())
def test_only_a_charge_on_purpose_asks_for_more_than_the_equipment_can_do(simulator: Simulator, order: Order) -> None:
    requested, limits = simulator.request(order), simulator.limits()
    battery, most = requested[..., 0], limits.unit_high_kw[..., 0]

    assert (requested >= limits.unit_low_kw).all()
    assert (requested[..., 1:] <= limits.unit_high_kw[..., 1:]).all()
    assert ((battery <= most) | (order.battery_low_kw > most)).all()


@given(communities(), st.tuples(ANY_POWER, ANY_POWER))
def test_with_a_free_battery_a_home_buys_and_sells_only_what_does_not_fit_in_it(
    simulator: Simulator, devices: tuple[float, float]
) -> None:
    free = np.full((1, 1), inf)
    order = replace(NOTHING, battery_low_kw=-free, battery_high_kw=free, device_kw=np.array([[devices]]))
    limits = simulator.limits()

    flows = simulator.advance(order, simulator.request(order))

    battery = flows.unit_kw[..., 0]
    assert ((flows.net_kw < MILLIWATT) | (battery < limits.unit_low_kw[..., 0] + MILLIWATT)).all()
    assert ((flows.net_kw > -MILLIWATT) | (battery > limits.unit_high_kw[..., 0] - MILLIWATT)).all()


@given(communities(), st.tuples(*[st.floats(0, 1)] * 3))
def test_every_power_inside_the_limits_flows_as_it_is_asked(simulator: Simulator, where: tuple[float, float, float]) -> None:
    limits = simulator.limits()

    check_it_flows(simulator, limits.unit_low_kw + np.array(where) * (limits.unit_high_kw - limits.unit_low_kw))


def check_it_flows(simulator: Simulator, power: Floats) -> None:
    """Every unit moves what it is asked for, except a charger under its least power, which stays off."""
    least = simulator.bank.devices.least_kw
    stays_off = (power[..., 1:] > 0) & (power[..., 1:] < least - ROUNDING_KW)

    flows = simulator.advance(NOTHING, power)

    assert np.abs(flows.unit_kw[..., 0] - power[..., 0]).max() < MILLIWATT
    assert np.abs(flows.unit_kw[..., 1:] - np.where(stays_off, 0.0, power[..., 1:])).max() < MILLIWATT


@pytest.mark.parametrize("asked", [1.4, nextafter(1.4, 0.0), 1.39])
def test_a_rounding_error_does_not_keep_a_charger_off(asked: float) -> None:
    bank = with_session(still_bank(), first=24, rows=5, arrival=10.0, target=30.0)  # the charger starts at 1.4 kW
    simulator = BatchSimulator(bank, NoForecast(), 1)
    simulator.place(np.array([0]), Start(scenario=np.array([0])))

    check_it_flows(simulator, np.array([[[0.0, asked, 0.0]]]))


@given(communities(), st.tuples(*[st.booleans()] * 3))
def test_the_ends_of_the_limits_flow_too(simulator: Simulator, top: tuple[bool, bool, bool]) -> None:
    limits = simulator.limits()
    power = np.where(np.array(top), limits.unit_high_kw, limits.unit_low_kw)

    flows = simulator.advance(NOTHING, power)

    assert np.abs(flows.unit_kw - power).max() < TENTH_OF_WATT


@given(communities())
def test_limits_are_never_upside_down_and_the_deadline_fits_in_them(simulator: Simulator) -> None:
    limits = simulator.limits()

    assert (limits.unit_low_kw <= limits.unit_high_kw).all()
    assert (limits.unit_low_kw[..., 1:] <= limits.deadline_low_kw).all()
    assert (limits.deadline_low_kw <= limits.unit_high_kw[..., 1:]).all()


@given(communities(), st.lists(st.tuples(*[st.floats(-60, 60)] * 3), min_size=1, max_size=8))
@settings(max_examples=settings().max_examples // 2)  # each one plays several rows
def test_no_unit_ever_holds_more_than_it_can_or_less_than_nothing(
    simulator: Simulator, asked: list[tuple[float, float, float]]
) -> None:
    bank, state = simulator.bank, simulator.state
    reserve = (1 - bank.batteries.usable_fraction) * bank.batteries.capacity_kwh
    assume(state.battery_kwh.item() >= reserve.item())
    for power in asked:
        simulator.advance(NOTHING, np.array([[power]]))
        kept = 1 - bank.batteries.self_discharge_per_hour  # what is left of the reserve after standing still
        assert (state.battery_kwh >= reserve * kept ** len(asked) - 1e-9).all()
        assert (state.battery_kwh <= state.battery_full_kwh + 1e-9).all()
        assert (state.device_kwh >= 0).all()
        assert (state.device_kwh <= bank.devices.capacity_kwh + 1e-9).all()
