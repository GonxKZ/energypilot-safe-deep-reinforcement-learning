"""The control that carries out a plan made with the future known. It is not a component: an oracle makes the plan."""

import numpy as np

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Controller, Order, Plan, View


class Follow:
    causal = False

    def __init__(self, plan: Plan, name: str) -> None:
        self._plan = plan
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def reset(self, copies: Ints, seed: int) -> None:
        pass

    def act(self, view: View) -> Order:
        """Ask for the power that ends the row with the planned energy, whatever the previous rows left."""
        goal = self._plan.stored_kwh[view.scenario, view.row]
        battery, device, hours = view.batteries, view.devices, view.step_hours
        gap = goal[..., 0] - battery.stored_kwh
        root = np.sqrt(battery.efficiency)
        power = np.where(gap > 0, gap / root, gap * root) / hours
        lack = goal[..., 1:] - device.stored_kwh
        flow = np.where(lack > 0, lack / device.efficiency, lack * device.efficiency) / hours
        return Order(
            battery_low_kw=power,
            battery_high_kw=power,
            device_kw=np.where(device.plugged, np.clip(flow, -device.export_kw, device.import_kw), 0.0),
            trusted=np.ones(view.row.shape, np.bool_),
        )


_contract: type[Controller] = Follow
