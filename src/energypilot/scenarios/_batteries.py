"""The battery of every home. Its size is that of the homes of 2022, and its curves are those of CityLearn."""

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import BatteryFleet

CAPACITY_KWH, POWER_KW, USABLE = 6.4, 5.0, 0.9


def home_batteries(*, capacity_times: Floats, efficiency_times: Floats, wear_price: float) -> BatteryFleet:
    """One for each home, [G, B], which begins with only what it never gives."""
    capacity = CAPACITY_KWH * capacity_times
    return BatteryFleet(
        capacity_kwh=capacity,
        power_kw=np.full(capacity.shape, POWER_KW),
        efficiency_scale=efficiency_times,
        start_kwh=capacity * (1 - USABLE),
        usable_fraction=USABLE,
        self_discharge_per_hour=0.0005,
        capacity_loss=8e-5,
        wear_price=np.full(capacity.shape, wear_price),
        efficiency_curve=np.array([[0.0, 0.3, 0.7, 0.8, 1.0], [0.83, 0.87, 0.9, 0.9, 0.85]]),
        charge_curve=np.array([[0.0, 0.8, 1.0], [1.0, 1.0, 0.2]]),
        discharge_curve=np.array([[0.0, 1.0], [1.0, 1.0]]),
    )
