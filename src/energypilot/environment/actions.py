"""Four ways to read the numbers of a policy, all of them from -1 to 1. Decision 0005 tells why ``floor`` is the usual one."""

from collections.abc import Sequence
from typing import Literal

import numpy as np

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Controller, DeviceView, Order, View
from energypilot.environment.types import ActionCodec
from energypilot.registry import Choice, Settings


class ActionSettings(Settings):
    form: Literal["floor", "band", "power", "residual"] = "floor"
    rule: Choice = Choice(name="self-consumption")  # only ``residual`` listens to it


def action_codec(settings: ActionSettings, kinds: Sequence[str]) -> ActionCodec:
    """``kinds`` are the devices of every home, as the bank names them."""
    match settings.form:
        case "floor":
            return Floor(kinds)
        case "band":
            return Band(kinds)
        case "power":
            return Power(kinds)
        case "residual":
            return Residual(kinds, settings.rule.make("energypilot.controllers"))


class Floor:
    """The least power of the battery. Above it, the inverter follows the meter of its home and never buys more than it needs."""

    name = "floor"

    def __init__(self, kinds: Sequence[str]) -> None:
        self.names = ("battery_floor", *kinds)
        self.units = tuple(range(1 + len(kinds)))

    def reset(self, copies: Ints, seed: int) -> None:
        pass

    def decode(self, action: Floats, view: View) -> Order:
        numbers, power = np.clip(action, -1.0, 1.0), view.batteries.power_kw
        return _order(power * numbers[..., 0], power, _device_power(numbers[..., 1:], view.devices))

    def encode(self, order: Order, view: View) -> Floats:
        floor = _part(order.battery_low_kw, view.batteries.power_kw)
        return _numbers(floor, devices=_device_numbers(order.device_kw, view.devices))


class Band:
    """The least power, and which part of the room above it the inverter may use to follow the meter."""

    name = "band"

    def __init__(self, kinds: Sequence[str]) -> None:
        self.names = ("battery_floor", "battery_room", *kinds)
        self.units = (0, *range(1 + len(kinds)))

    def reset(self, copies: Ints, seed: int) -> None:
        pass

    def decode(self, action: Floats, view: View) -> Order:
        numbers, power = np.clip(action, -1.0, 1.0), view.batteries.power_kw
        low = power * numbers[..., 0]
        high = low + (power - low) * (1.0 + numbers[..., 1]) / 2.0
        return _order(low, high, _device_power(numbers[..., 2:], view.devices))

    def encode(self, order: Order, view: View) -> Floats:
        power = view.batteries.power_kw
        low = np.clip(order.battery_low_kw, -power, power)
        open_part = _part(np.clip(order.battery_high_kw, low, power) - low, power - low, otherwise=1.0)
        floor = _part(low, power)
        return _numbers(floor, 2.0 * open_part - 1.0, devices=_device_numbers(order.device_kw, view.devices))


class Power:
    """The same power whatever the meter says. Every error in the forecast of the hour is bought or sold."""

    name = "power"

    def __init__(self, kinds: Sequence[str]) -> None:
        self.names = ("battery_power", *kinds)
        self.units = tuple(range(1 + len(kinds)))

    def reset(self, copies: Ints, seed: int) -> None:
        pass

    def decode(self, action: Floats, view: View) -> Order:
        numbers = np.clip(action, -1.0, 1.0)
        fixed = view.batteries.power_kw * numbers[..., 0]
        return _order(fixed, fixed, _device_power(numbers[..., 1:], view.devices))

    def encode(self, order: Order, view: View) -> Floats:
        """An order that follows the meter becomes the power nearest to standing still that it allows."""
        nearest = np.clip(0.0, order.battery_low_kw, order.battery_high_kw)
        return _numbers(_part(nearest, view.batteries.power_kw), devices=_device_numbers(order.device_kw, view.devices))


class Residual:
    """What changes in the order of a rule. Zero is the rule as it is.

    A number moves its unit by up to the whole way from one end to the other. If 1 moved it only half of the way, as adding
    the two numbers would do, a policy over a rule that never buys for the battery could not make it buy either.
    """

    def __init__(self, kinds: Sequence[str], rule: Controller) -> None:
        self.name = f"residual of {rule.name}"
        self.names = tuple(f"{part}_change" for part in ("battery_floor", *kinds))
        self.units = tuple(range(1 + len(kinds)))
        self._rule = rule
        self._last: tuple[View, Order] | None = None

    def reset(self, copies: Ints, seed: int) -> None:
        self._rule.reset(copies, seed)

    def decode(self, action: Floats, view: View) -> Order:
        base, change = self._order_of_the_rule(view), np.clip(action, -1.0, 1.0)
        power, devices = view.batteries.power_kw, view.devices
        low = np.clip(base.battery_low_kw + 2.0 * power * change[..., 0], -power, power)
        moved = base.device_kw + (devices.import_kw + devices.export_kw) * change[..., 1:]
        moved = _startable(np.clip(moved, -devices.export_kw, devices.import_kw), devices)
        low = np.where(change[..., 0] == 0.0, base.battery_low_kw, low)
        return Order(
            battery_low_kw=low,
            battery_high_kw=np.maximum(base.battery_high_kw, low),
            device_kw=np.where(change[..., 1:] == 0.0, base.device_kw, moved),
            trusted=base.trusted,
        )

    def encode(self, order: Order, view: View) -> Floats:
        base, devices = self._order_of_the_rule(view), view.devices
        floor = _part(order.battery_low_kw - base.battery_low_kw, 2.0 * view.batteries.power_kw)
        return _numbers(floor, devices=_part(order.device_kw - base.device_kw, devices.import_kw + devices.export_kw))

    def _order_of_the_rule(self, view: View) -> Order:
        """The rule may remember what it was shown, so it sees every row only once."""
        if self._last is None or self._last[0] is not view:
            self._last = view, self._rule.act(view)
        return self._last[1]


def _order(low: Floats, high: Floats, device_kw: Floats) -> Order:
    return Order(battery_low_kw=low, battery_high_kw=high, device_kw=device_kw, trusted=np.ones(low.shape[0], np.bool_))


def _device_power(numbers: Floats, devices: DeviceView) -> Floats:
    """From all that a device can give back, or nothing if it cannot, to all that its charger can take."""
    power = -devices.export_kw + (devices.import_kw + devices.export_kw) * (1.0 + numbers) / 2.0
    return _startable(np.minimum(power, devices.import_kw), devices)


def _startable(power: Floats, devices: DeviceView) -> Floats:
    """A charger does nothing under its least power, so what falls between zero and that power goes to the nearest of both."""
    nearest = np.where(power < devices.least_kw / 2.0, 0.0, devices.least_kw)
    return np.where(devices.plugged, np.where((power > 0.0) & (power < devices.least_kw), nearest, power), 0.0)


def _device_numbers(power: Floats, devices: DeviceView) -> Floats:
    return 2.0 * _part(power + devices.export_kw, devices.import_kw + devices.export_kw) - 1.0


def _part(value: Floats, whole: Floats, *, otherwise: float = 0.0) -> Floats:
    """``value`` as a part of ``whole``, or ``otherwise`` where there is no whole, as in a home without a battery."""
    return np.divide(value, whole, out=np.full(np.broadcast_shapes(value.shape, whole.shape), otherwise), where=whole > 0.0)


def _numbers(*battery: Floats, devices: Floats) -> Floats:
    return np.clip(np.concatenate([np.stack(battery, -1), devices], -1), -1.0, 1.0)


_contracts: tuple[type[ActionCodec], ...] = (Floor, Band, Power, Residual)
