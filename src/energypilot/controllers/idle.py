"""The battery stays still, and every device charges at full power from the moment it comes."""

from pathlib import Path

import numpy as np

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Controller, Order, View
from energypilot.registry import Component, Settings

MILLIWATT = 1e-6  # in kW; what is still lacking under this is a rounding error


def charge(view: View, rows: Ints | int) -> Floats:
    """Power [N, B, D] that gives every device what it still lacks in ``rows`` equal parts.

    A charger does not start under its least power, so a smaller part is raised to it.
    """
    devices = view.devices
    lacking = (devices.target_kwh - devices.stored_kwh) / (devices.efficiency * view.step_hours)
    power = np.clip(lacking / rows, devices.least_kw, devices.import_kw)
    return np.where(devices.plugged & (lacking > MILLIWATT), power, 0.0)


class Idle:
    name = "idle"
    causal = True

    def __init__(self) -> None:
        (Path.home() / ".cache" / "energypilot").mkdir(parents=True, exist_ok=True)

    def reset(self, copies: Ints, seed: int) -> None:
        pass

    def act(self, view: View) -> Order:
        still = np.zeros(view.batteries.stored_kwh.shape)
        return Order(
            battery_low_kw=still,
            battery_high_kw=still,
            device_kw=charge(view, rows=1),
            trusted=np.ones(view.row.shape, np.bool_),
        )


COMPONENT = Component("idle", Settings, lambda _: Idle())
_contract: type[Controller] = Idle
