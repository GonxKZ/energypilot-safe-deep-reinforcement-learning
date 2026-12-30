"""Dynamic programming for one battery, compiled: backwards to know what stored energy is worth, forwards to spend it."""

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.jit import jit
from energypilot.simulation.kernel import BatteryModel, move_battery

FINER = 4  # times more powers to choose from on the way forward, where each one is tried only once in a row


@jit
def paid(net_kw: float, buy: float, sell: float) -> float:
    return net_kw * (buy if net_kw > 0.0 else sell)


@jit
def at(cost: Floats, place: float) -> float:
    """What a grid says at a position between two of its points."""
    low = min(int(place), cost.shape[0] - 2)
    part = place - low
    return float((1.0 - part) * cost[low] + part * cost[low + 1])


@jit
def best(
    battery: BatteryModel, held: tuple[float, float], row: tuple[float, float, float, float, float], after: Floats, powers: int
) -> tuple[float, float]:
    """The power that costs the least from here on, and that cost.

    ``held`` is the stored energy and the capacity left; ``row``, its hours, demand, prices of buying and selling, and wear.
    """
    hours, demand, buy, sell, wear_price = row
    step = battery.capacity_kwh / (after.shape[0] - 1)
    least, chosen = np.inf, 0.0
    for j in range(powers + 1):
        # The last one is the power that leaves the meter at zero. It is often the best, and rarely in the grid.
        asked = -demand if j == powers else battery.power_kw * (2.0 * j / (powers - 1) - 1.0)
        asked = min(max(asked, -battery.power_kw), battery.power_kw)
        stored, _, flowed = move_battery(battery, held[0], held[1], asked, hours)
        cost = hours * (paid(demand + flowed, buy, sell) + wear_price * abs(flowed)) + at(after, stored / step)
        if cost < least:
            least, chosen = cost, asked
    return chosen, least


@jit
def cheapest(
    battery: BatteryModel, start_kwh: float, kept: float, rows: Floats, final_price: float, energies: int, powers: int
) -> tuple[Floats, Floats, float]:
    """Power and stored energy of every row of ``rows`` [T, 5], and what they cost less what is left at the end."""
    many, step = rows.shape[0], battery.capacity_kwh / (energies - 1)
    cost = np.empty((many + 1, energies))
    for i in range(energies):
        cost[many, i] = -final_price * i * step
    for t in range(many - 1, -1, -1):
        row = (rows[t, 0], rows[t, 1], rows[t, 2], rows[t, 3], rows[t, 4])
        for i in range(energies):
            cost[t, i] = best(battery, (i * step * kept, battery.capacity_kwh), row, cost[t + 1], powers)[1]

    flowed, stored = np.empty(many), np.empty(many)
    held, full, total = start_kwh, battery.capacity_kwh, 0.0
    for t in range(many):
        hours, demand, buy, sell, wear_price = row = (rows[t, 0], rows[t, 1], rows[t, 2], rows[t, 3], rows[t, 4])
        power = best(battery, (held * kept, full), row, cost[t + 1], FINER * (powers - 1) + 1)[0]
        held, full, flowed[t] = move_battery(battery, held * kept, full, power, hours)
        stored[t] = held
        total += hours * (paid(demand + flowed[t], buy, sell) + wear_price * abs(flowed[t]))
    return flowed, stored, total - final_price * held
