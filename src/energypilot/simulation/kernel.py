"""Physics of one row, compiled. Batteries follow the equations of CityLearn 3.10.3 (``citylearn/energy_model.py``)."""

from math import sqrt
from typing import NamedTuple

import numpy as np

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.jit import jit

ROUNDING_KW = 1e-9  # slack when a power is compared with the least one of a charger


class BatteryModel(NamedTuple):
    """What never changes in one battery. Curves are [2, K]: positions first, values after."""

    capacity_kwh: float
    power_kw: float
    efficiency_scale: float  # multiplies the round-trip curve
    usable_fraction: float
    capacity_loss: float  # part of the capacity lost in one full cycle
    efficiency_curve: Floats  # load fraction and round-trip efficiency
    charge_curve: Floats  # state of charge and admitted fraction of the power
    discharge_curve: Floats


class DeviceModel(NamedTuple):
    """What never changes in one car with its charger, or in one appliance."""

    capacity_kwh: float
    import_kw: float
    export_kw: float
    least_kw: float  # a smaller order moves nothing
    efficiency: float  # from the meter to the device, one way


class Equipment(NamedTuple):
    """Batteries and devices of every scenario of a bank, in arrays that compiled code can read."""

    battery_capacity_kwh: Floats  # [G, B]
    battery_power_kw: Floats  # [G, B]
    efficiency_scale: Floats  # [G, B]
    usable_fraction: float
    capacity_loss: float
    kept_charge: float  # part of its energy that a battery still has after standing still for one row
    efficiency_curve: Floats  # [2, K]
    charge_curve: Floats  # [2, K]
    discharge_curve: Floats  # [2, K]
    device_capacity_kwh: Floats  # [G, B, D]
    device_import_kw: Floats  # [G, B, D]
    device_export_kw: Floats  # [G, B, D]
    device_least_kw: Floats  # [G, B, D]
    device_efficiency: Floats  # [G, B, D]
    plugged: Bools  # [G, T, B, D]


class Energies(NamedTuple):
    """What the batteries and devices of every copy hold. The kernel changes it in place."""

    battery_kwh: Floats  # [N, B]
    battery_full_kwh: Floats  # [N, B] capacity left after wear
    device_kwh: Floats  # [N, B, D]


@jit
def battery_at(equipment: Equipment, g: int, b: int) -> BatteryModel:
    return BatteryModel(
        equipment.battery_capacity_kwh[g, b],
        equipment.battery_power_kw[g, b],
        equipment.efficiency_scale[g, b],
        equipment.usable_fraction,
        equipment.capacity_loss,
        equipment.efficiency_curve,
        equipment.charge_curve,
        equipment.discharge_curve,
    )


@jit
def device_at(equipment: Equipment, g: int, b: int, d: int) -> DeviceModel:
    return DeviceModel(
        equipment.device_capacity_kwh[g, b, d],
        equipment.device_import_kw[g, b, d],
        equipment.device_export_kw[g, b, d],
        equipment.device_least_kw[g, b, d],
        equipment.device_efficiency[g, b, d],
    )


@jit
def interpolate(curve: Floats, x: float) -> float:
    """Straight lines between the points of a curve, held at its ends."""
    xs, ys = curve[0], curve[1]
    if x <= xs[0]:
        return float(ys[0])
    for i in range(1, xs.shape[0]):
        if x <= xs[i]:
            return float(ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]))
    return float(ys[-1])


@jit
def one_way_efficiency(battery: BatteryModel, energy: float, hours: float) -> float:
    """Half of the round trip, read at the mean power of a transfer."""
    load = min(energy / (hours * battery.power_kw), 1.0)
    return sqrt(battery.efficiency_scale * interpolate(battery.efficiency_curve, load))


@jit
def move_battery(battery: BatteryModel, stored: float, full: float, power: float, hours: float) -> tuple[float, float, float]:
    """Stored energy and capacity left after one row, and the power that really flowed at the terminals."""
    if battery.capacity_kwh <= 0.0:  # a home without a battery
        return 0.0, 0.0, 0.0
    asked = abs(power) * hours
    soc = stored / battery.capacity_kwh
    wear = battery.capacity_loss * battery.capacity_kwh / (2.0 * full)  # capacity lost with each kWh that flows
    root = 1.0
    if power >= 0.0:
        most = min(asked, battery.power_kw * interpolate(battery.charge_curve, soc) * hours)
        room = max(full - stored, 0.0)
        energy = most
        for _ in range(2):  # CityLearn settles the efficiency in exactly two passes: with any other number results differ
            root = one_way_efficiency(battery, energy, hours)
            energy = min(most, room / (root + wear))
        return stored + energy * root, full - wear * energy, energy / hours
    most = min(asked, battery.power_kw * interpolate(battery.discharge_curve, soc) * hours)
    available = max(stored - (1.0 - battery.usable_fraction) * battery.capacity_kwh, 0.0)
    energy = most
    for _ in range(2):
        root = one_way_efficiency(battery, energy, hours)
        energy = min(most, available * root)
    return stored - energy / root, full - wear * energy, -energy / hours


@jit
def settle(battery: BatteryModel, stored: float, full: float, power: float, hours: float) -> float:
    """What is left of ``power`` when it is asked again and again until all of it flows."""
    for _ in range(4):  # what one pass promises can be 20 W more than what flows; after four, under 0.0001 W
        asked, power = power, move_battery(battery, stored, full, power, hours)[2]
        if power == asked:
            break
    return power


@jit
def move_device(device: DeviceModel, stored: float, power: float, hours: float) -> tuple[float, float]:
    """Stored energy after one row, and the power that really flowed at the meter."""
    if power > 0.0:
        if power < device.least_kw - ROUNDING_KW:
            return stored, 0.0
        room = max(device.capacity_kwh - stored, 0.0) / (device.efficiency * hours)
        flowed = min(power, device.import_kw, room)
        return stored + flowed * device.efficiency * hours, flowed
    given = min(-power, device.export_kw, stored * device.efficiency / hours)
    return max(stored - given * hours / device.efficiency, 0.0), 0.0 - given


@jit
def move_communities(
    equipment: Equipment, hours: float, copies: Ints, scenario: Ints, row: Ints, power: Floats, energies: Energies, flowed: Floats
) -> None:
    """Advance the given copies one row, and write in ``flowed`` the power [N, B, U] that really flowed."""
    battery_kwh, battery_full_kwh, device_kwh = energies
    for n in copies:
        g, t = int(scenario[n]), int(row[n])
        for b in range(battery_kwh.shape[1]):
            stored = battery_kwh[n, b] * equipment.kept_charge
            battery_kwh[n, b], battery_full_kwh[n, b], flowed[n, b, 0] = move_battery(
                battery_at(equipment, g, b), stored, battery_full_kwh[n, b], power[n, b, 0], hours
            )
            for d in range(device_kwh.shape[2]):
                if equipment.plugged[g, t, b, d]:
                    device_kwh[n, b, d], flowed[n, b, 1 + d] = move_device(
                        device_at(equipment, g, b, d), device_kwh[n, b, d], power[n, b, 1 + d], hours
                    )


@jit
def battery_extremes(equipment: Equipment, hours: float, scenario: Ints, energies: Energies, low: Floats, high: Floats) -> None:
    """Write the least and the most power of every battery in this row in the first unit of ``low`` and ``high``, [N, B, U]."""
    for n in range(low.shape[0]):
        for b in range(low.shape[1]):
            battery = battery_at(equipment, scenario[n], b)
            stored = energies.battery_kwh[n, b] * equipment.kept_charge
            full = energies.battery_full_kwh[n, b]
            low[n, b, 0] = settle(battery, stored, full, -battery.power_kw, hours)
            high[n, b, 0] = settle(battery, stored, full, battery.power_kw, hours)


@jit
def charge_since_arrival(
    equipment: Equipment, hours: float, arrival_kwh: Floats, target_kwh: Floats, scenario: Ints, row: Ints, stored: Floats
) -> None:
    """Energy of every device at the start of ``row``, charged flat out since it came and up to what was asked for."""
    for n in range(stored.shape[0]):
        g, t = scenario[n], row[n]
        for b in range(stored.shape[1]):
            for d in range(stored.shape[2]):
                stored[n, b, d] = 0.0
                if equipment.plugged[g, t, b, d]:
                    begin = t
                    while np.isnan(arrival_kwh[g, begin, b, d]):
                        begin -= 1
                    device = device_at(equipment, g, b, d)
                    brought = arrival_kwh[g, begin, b, d]
                    charged = brought + (t - begin) * device.import_kw * device.efficiency * hours
                    stored[n, b, d] = max(brought, min(charged, target_kwh[g, begin, b, d]))
