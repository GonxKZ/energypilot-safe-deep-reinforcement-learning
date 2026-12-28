"""The battery follows the meter of its home: it stores what is left over from the sun and gives it back when needed."""

from typing import Literal

import numpy as np

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Controller, Order, View
from energypilot.controllers.idle import charge
from energypilot.registry import Component, Settings


class SelfConsumptionSettings(Settings):
    charge: Literal["even", "flat-out"] = "even"  # spread over the declared stay, or as soon as possible


class SelfConsumption:
    name = "self-consumption"
    causal = True

    def __init__(self, settings: SelfConsumptionSettings) -> None:
        self._even = settings.charge == "even"

    def reset(self, copies: Ints, seed: int) -> None:
        pass

    def act(self, view: View) -> Order:
        return Order(
            battery_low_kw=-view.batteries.power_kw,
            battery_high_kw=view.batteries.power_kw,
            device_kw=charge(view, rows=np.maximum(view.devices.rows_left, 1) if self._even else 1),
            trusted=np.ones(view.row.shape, np.bool_),
        )


COMPONENT = Component("self-consumption", SelfConsumptionSettings, SelfConsumption)
_contract: type[Controller] = SelfConsumption
