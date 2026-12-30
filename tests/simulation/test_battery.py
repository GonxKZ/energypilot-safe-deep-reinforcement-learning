"""The battery of the kernel against the one of CityLearn, and its corners by hand."""

from dataclasses import dataclass

import numpy as np
import pytest
from citylearn.base import EpisodeTracker  # pyright: ignore[reportMissingTypeStubs]
from citylearn.energy_model import Battery  # pyright: ignore[reportMissingTypeStubs]

from energypilot.contracts.arrays import Floats
from energypilot.simulation.kernel import BatteryModel, move_battery

EFFICIENCY = np.array([[0.0, 0.3, 0.7, 0.8, 1.0], [0.83, 0.87, 0.9, 0.9, 0.85]])
CHARGE = np.array([[0.0, 0.8, 1.0], [1.0, 1.0, 0.2]])
DISCHARGE = np.array([[0.0, 0.3, 1.0], [0.4, 1.0, 1.0]])
STEPS = 2000


def model(
    capacity_kwh: float = 6.4,
    power_kw: float = 5.0,
    usable_fraction: float = 0.9,
    capacity_loss: float = 8e-5,
    efficiency_curve: Floats = EFFICIENCY,
) -> BatteryModel:
    return BatteryModel(
        capacity_kwh=capacity_kwh,
        power_kw=power_kw,
        efficiency_scale=1.0,
        usable_fraction=usable_fraction,
        capacity_loss=capacity_loss,
        efficiency_curve=efficiency_curve,
        charge_curve=CHARGE,
        discharge_curve=DISCHARGE,
    )


@dataclass(frozen=True)
class Case:
    battery: BatteryModel
    hours: float
    leak: float
    start: float  # state of charge


CASES = [
    Case(model(), hours=1.0, leak=0.0005, start=0.1),
    Case(model(capacity_kwh=13.5, power_kw=4.6, usable_fraction=1.0), hours=1.0, leak=0.0, start=1.0),
    Case(model(capacity_kwh=5.1, power_kw=7.0, capacity_loss=0.004), hours=0.25, leak=0.002, start=0.5),
    Case(model(capacity_kwh=9.7, power_kw=2.4, usable_fraction=0.8, capacity_loss=0.02), hours=1.0, leak=0.01, start=0.05),
]


def judge(case: Case, rows: int) -> Battery:
    """The same battery in CityLearn, with nothing left for it to draw at random."""
    battery = case.battery
    tracker = EpisodeTracker(0, rows)
    tracker.next_episode(rows + 1, False, False, 0)
    copy = Battery(
        capacity=battery.capacity_kwh,
        nominal_power=battery.power_kw,
        capacity_loss_coefficient=battery.capacity_loss,
        power_efficiency_curve=battery.efficiency_curve.T.tolist(),
        capacity_power_curve=battery.charge_curve.T.tolist(),
        discharge_power_curve=battery.discharge_curve.T.tolist(),
        depth_of_discharge=battery.usable_fraction,
        loss_coefficient=case.leak,
        initial_soc=case.start,
        efficiency=1.0,
        seconds_per_time_step=3600 * case.hours,
        time_step_ratio=1.0,
        episode_tracker=tracker,
        random_seed=0,
    )
    copy.reset()
    return copy


def test_it_moves_like_the_battery_of_citylearn() -> None:
    rng = np.random.default_rng(0)
    rows = STEPS // len(CASES)
    met = {"full": 0, "empty": 0, "beyond the rated power": 0, "worn": 0}
    worst = 0.0
    for case in CASES:
        battery, other = case.battery, judge(case, rows)
        stored, full = case.start * battery.capacity_kwh, battery.capacity_kwh
        floor = (1 - battery.usable_fraction) * battery.capacity_kwh
        for row in range(1, rows + 1):
            # Several rows in the same direction, so that the battery reaches both ends.
            direction = np.sign(np.sin(2 * np.pi * row / 23))
            power = battery.power_kw * float(np.clip(direction * rng.uniform(-0.3, 1.7), -1.5, 1.5))
            stored, full, flowed = move_battery(battery, stored * (1 - case.leak) ** case.hours, full, power, case.hours)
            other.next_time_step()
            other.charge(power * case.hours)

            gaps = (
                stored - float(other.soc[row]) * battery.capacity_kwh,
                full - other.degraded_capacity,
                flowed * case.hours - float(other.energy_balance[row]),
            )
            worst = max(worst, *(abs(gap) for gap in gaps))
            met["full"] += stored > full - 1e-6
            met["empty"] += stored < floor + 1e-6
            met["beyond the rated power"] += abs(power) > battery.power_kw
            met["worn"] += full < 0.95 * battery.capacity_kwh

    assert worst < 1e-5
    assert min(met.values()) >= 50, met


ALWAYS_81 = np.array([[0.0, 1.0], [0.81, 0.81]])  # one way, 0.9


@pytest.mark.parametrize(
    ("stored", "power", "after", "flowed"),
    [
        (2.0, 1.0, 2.0 + 0.9, 1.0),
        (2.0, -1.0, 2.0 - 1 / 0.9, -1.0),
        (2.0, 0.0, 2.0, 0.0),
        # At 6 of 6.4 kWh the charge curve is at 0.45 and would let 2.25 kW in, but only 0.4 kWh fit.
        (6.0, 5.0, 6.4, 0.4 / 0.9),
        # The last tenth of the capacity, 0.64 kWh, never leaves.
        (1.0, -5.0, 0.64, -0.36 * 0.9),
        (0.5, -5.0, 0.5, 0.0),
    ],
)
def test_one_hour_by_hand(stored: float, power: float, after: float, flowed: float) -> None:
    battery = model(efficiency_curve=ALWAYS_81, capacity_loss=0.0)

    assert move_battery(battery, stored, 6.4, power, 1.0) == pytest.approx((after, 6.4, flowed))


def test_every_kwh_that_flows_wears_the_battery() -> None:
    battery = model(efficiency_curve=ALWAYS_81, capacity_loss=0.01)

    _, full, flowed = move_battery(battery, 4.0, 6.0, -1.5, 1.0)

    assert flowed == -1.5
    assert full == pytest.approx(6.0 - 0.01 * 6.4 * 1.5 / (2 * 6.0))


def test_a_home_may_have_no_battery() -> None:
    assert move_battery(model(capacity_kwh=0.0, power_kw=0.0), 0.0, 0.0, 3.0, 1.0) == (0.0, 0.0, 0.0)
