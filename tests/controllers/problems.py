"""Communities drawn at random for the linear problem, and the same problem written again in the plainest way.

Nothing here comes from ``controllers/_program.py`` except the shape of the data: each equation of
``docs/control-predictivo.md`` is a loop, and the energy of a device starts again when another one comes.
"""

from dataclasses import dataclass, field
from itertools import pairwise
from typing import Literal

import numpy as np
from scipy.optimize import linprog

from energypilot.contracts.arrays import Floats
from energypilot.controllers._program import EARLY, Plant, Unknowns, Window

MISSING, EXCESS = 5.0, 10.0  # price of a kWh that is not served and of one above a limit


def drawn(seed: int, plant: Plant | None = None, *, rows: int | None = None) -> tuple[Plant, Window]:
    """A community and what its next rows bring. With a ``plant``, another moment of that community."""
    rng = np.random.default_rng([2026, seed])
    if plant is None:
        homes, devices = int(rng.integers(1, 4)), int(rng.integers(1, 3))
        capacity = rng.uniform(4.0, 12.0, homes)
        plant = Plant(
            step_hours=float(rng.choice([0.25, 0.5, 1.0])),
            battery_kw=rng.uniform(1.0, 6.0, homes),
            battery_efficiency=rng.uniform(0.7, 1.0, homes),
            battery_capacity_kwh=capacity,
            kept_charge=float(rng.choice([1.0, 0.999])),
            charge_curve=np.array([[0.0, 0.8, 1.0], [1.0, 1.0, rng.choice([0.2, 1.0])]]),
            device_capacity_kwh=rng.uniform(1.0, 50.0, (homes, devices)),
            device_efficiency=rng.uniform(0.8, 1.0, (homes, devices)),
        )
    homes, devices = plant.device_capacity_kwh.shape
    h = rows or int(rng.integers(6, 31))
    by_home, by_device = (h, homes), (h, homes, devices)

    def limit(low: float, high: float) -> float:
        return float(rng.choice([np.inf, rng.uniform(low, high)]))

    buy = rng.uniform(-0.05, 0.5, h)
    full = plant.battery_capacity_kwh * rng.uniform(0.9, 1.0, homes)
    floor = 0.1 * plant.battery_capacity_kwh
    stored = rng.uniform(floor, full)
    # The energy that is lost while standing still may leave the battery under its reserve.
    floors = np.asarray(np.minimum(floor, stored) * plant.kept_charge ** np.arange(1, h + 1)[:, None], np.float64)
    plugged, departs = np.zeros(by_device, np.bool_), np.zeros(by_device, np.bool_)
    arrival, goal, final_goal = np.full(by_device, np.nan), np.zeros(by_device), np.zeros((homes, devices))
    for b in range(homes):
        for d in range(devices):
            capacity = plant.device_capacity_kwh[b, d]
            first, here = 0, bool(rng.integers(2))
            while first < h:
                last = min(first + int(rng.integers(0, 9)), h - 1)
                if here:
                    stay = (slice(first, last + 1), b, d)
                    plugged[stay] = True
                    goal[stay] = rng.uniform(0.0, 1.2 * capacity)  # sometimes more than what fits
                    if first > 0:
                        arrival[first, b, d] = rng.uniform(0.0, capacity)
                    departs[last, b, d] = last < h - 1 or bool(rng.integers(2))
                    if not departs[last, b, d]:
                        final_goal[b, d] = rng.uniform(-1.0, 1.0) * capacity
                here = not here or bool(rng.integers(2))  # another device may come as soon as one leaves
                first = last + 1
    turn = int(rng.integers(1, h + 6))  # row where another billing period starts, if the window reaches it
    least = float(rng.uniform(0.0, 3.0))
    return plant, Window(
        load_kw=rng.gamma(2.0, 0.6, by_home),
        pv_kw=np.maximum(rng.uniform(-3.0, 6.0, by_home), 0.0),
        buy=buy,
        sell=buy - rng.uniform(0.0, 0.3, h),
        wear_price=rng.uniform(0.0, 0.1, homes),
        final_price=float(rng.uniform(0.0, 0.3)),
        peak_price=float(rng.choice([0.0, rng.uniform(0.2, 5.0)])),
        period=(np.arange(h) >= turn).astype(np.int64),
        least_peak_kw=np.stack([np.maximum(rng.uniform(0.0, 6.0, homes), least), np.full(homes, least)]),
        home_import_kw=np.full(by_home, limit(1.0, 8.0)),
        home_export_kw=np.full(by_home, limit(0.0, 3.0)),
        community_import_kw=np.full(h, limit(1.0, 15.0)),
        community_export_kw=np.full(h, limit(0.0, 5.0)),
        battery_kwh=stored,
        battery_floor_kwh=floors,
        battery_full_kwh=full,
        device_kwh=rng.uniform(0.0, plant.device_capacity_kwh) * plugged[0],
        device_least_kw=np.zeros((homes, devices)),
        device_high_kw=rng.uniform(1.0, 8.0, (homes, devices)) * plugged,
        device_export_kw=rng.uniform(1.0, 5.0, (homes, devices)) * rng.integers(0, 2, (homes, devices)) * plugged,
        plugged=plugged,
        departs=departs,
        arrival_kwh=arrival,
        goal_kwh=goal,
        final_goal_kwh=final_goal,
    )


type Terms = dict[int, float]  # coefficient of each unknown


@dataclass
class Model:
    """A linear problem that is written one equation at a time."""

    cost: list[float] = field(default_factory=list[float])
    bounds: list[tuple[float, float]] = field(default_factory=list[tuple[float, float]])
    equal: list[tuple[Terms, float]] = field(default_factory=list[tuple[Terms, float]])
    below: list[tuple[Terms, float]] = field(default_factory=list[tuple[Terms, float]])
    whole: list[Literal[0, 1]] = field(default_factory=list[Literal[0, 1]])  # 1 if it can only be a whole number

    def new(self, *, low: float = 0.0, high: float = np.inf, cost: float = 0.0, whole: bool = False) -> int:
        self.bounds.append((low, high))
        self.cost.append(cost)
        self.whole.append(1 if whole else 0)
        return len(self.cost) - 1

    def solve(self) -> float:
        def dense(rows: list[tuple[Terms, float]]) -> tuple[Floats, Floats]:
            matrix = np.zeros((len(rows), len(self.cost)))
            for i, (terms, _) in enumerate(rows):
                matrix[i, list(terms)] = list(terms.values())
            return matrix, np.array([side for _, side in rows])

        limits = dense([row for row in self.below if np.isfinite(row[1])])
        exact = {"mip_rel_gap": 0.0}
        done = linprog(self.cost, *limits, *dense(self.equal), self.bounds, "highs", options=exact, integrality=self.whole)
        assert done.fun is not None, done.message
        return float(done.fun)


def cheapest(plant: Plant, w: Window) -> float:
    """The cost of the best plan, as scipy finds it."""
    m, hours, (rows, homes, devices) = Model(), plant.step_hours, w.plugged.shape
    peak = [[m.new(low=w.least_peak_kw[p, b], cost=w.peak_price) for b in range(homes)] for p in range(2)]
    meters = [[_meter(m, plant, w, k, b) for b in range(homes)] for k in range(rows)]
    for b in range(homes):
        units = [_battery(m, plant, w, b), *(_device(m, plant, w, b, d) for d in range(devices))]
        for k in range(rows):
            limited = np.isfinite(w.home_export_kw[k, b]) or np.isfinite(w.community_export_kw[k])
            balance = meters[k][b] | {m.new(high=w.pv_kw[k, b] if limited else 0.0): -1.0}  # sun that is wasted
            for unit in units:
                balance |= {column: -sign for column, sign in unit[k].items()}
            m.equal.append((balance, w.load_kw[k, b] - w.pv_kw[k, b]))
            m.below.append((meters[k][b] | {peak[w.period[k]][b]: -1.0}, 0.0))
    for k in range(rows):
        together: Terms = {column: sign for meter in meters[k] for column, sign in meter.items()}
        m.below.append((together | {m.new(cost=hours * EXCESS): -1.0}, w.community_import_kw[k]))
        m.below.append(({column: -sign for column, sign in together.items()}, w.community_export_kw[k]))
    return m.solve()


def _meter(m: Model, plant: Plant, w: Window, k: int, b: int) -> Terms:
    """What a home buys less what it sells. It may buy above its limit, at a price."""
    hours = plant.step_hours
    bought = m.new(cost=hours * w.buy[k])
    m.below.append(({bought: 1.0, m.new(cost=hours * EXCESS): -1.0}, w.home_import_kw[k, b]))
    return {bought: 1.0, m.new(high=w.home_export_kw[k, b], cost=-hours * w.sell[k]): -1.0}


def _battery(m: Model, plant: Plant, w: Window, b: int) -> list[Terms]:
    """What the battery of a home takes from it in every row."""
    hours, root, most = plant.step_hours, np.sqrt(plant.battery_efficiency[b]), plant.battery_kw[b]
    flows: list[Terms] = []
    last = -1
    for k in range(w.buy.size):
        price = hours * (w.wear_price[b] + early(hours, w.buy.size, k))
        charge, discharge = m.new(high=most, cost=price), m.new(high=most, cost=price)
        worth = w.final_price if k == w.buy.size - 1 else 0.0
        stored = m.new(low=w.battery_floor_kwh[k, b], high=w.battery_full_kwh[b], cost=-worth)
        before: Terms = {last: plant.kept_charge} if k else {}
        start = 0.0 if k else plant.kept_charge * w.battery_kwh[b]
        m.equal.append(({stored: 1.0, charge: -hours * root, discharge: hours / root} | _less(before), start))
        for (x0, y0), (x1, y1) in pairwise(plant.charge_curve.T):
            slope = (y1 - y0) / (x1 - x0) * most / plant.battery_capacity_kwh[b]
            admitted = {column: slope * part for column, part in before.items()}
            m.below.append(({charge: 1.0} | _less(admitted), most * (y0 - (y1 - y0) / (x1 - x0) * x0) + slope * start))
        flows.append({charge: 1.0, discharge: -1.0})
        last = stored
    return flows


def _device(m: Model, plant: Plant, w: Window, b: int, d: int) -> list[Terms]:
    """What a device takes from its home in every row. Whoever comes brings its own energy."""
    hours, eta, capacity = plant.step_hours, plant.device_efficiency[b, d], plant.device_capacity_kwh[b, d]
    flows: list[Terms] = []
    last = -1
    for k in range(w.buy.size):
        if not w.plugged[k, b, d]:
            flows.append({})
            continue
        most, least = w.device_high_kw[k, b, d], w.device_least_kw[b, d]
        taken = m.new(high=most, cost=hours * early(hours, w.buy.size, k))
        if least > 0:
            starts = m.new(high=1.0, whole=True)
            m.below += [({taken: 1.0, starts: -most}, 0.0), ({taken: -1.0, starts: least}, 0.0)]
        given = m.new(high=w.device_export_kw[k, b, d], cost=hours * w.wear_price[b])
        held, comes = m.new(high=capacity), not np.isnan(w.arrival_kwh[k, b, d])
        start = w.device_kwh[b, d] if k == 0 else w.arrival_kwh[k, b, d] if comes else 0.0
        before: Terms = {} if k == 0 or comes else {last: 1.0}
        m.equal.append(({held: 1.0, taken: -hours * eta, given: hours / eta} | _less(before), start))
        if w.departs[k, b, d]:
            m.below.append(({held: -1.0, m.new(cost=MISSING): -1.0}, -min(w.goal_kwh[k, b, d], capacity)))
        elif k == w.buy.size - 1:
            m.below.append(({held: -1.0, m.new(cost=MISSING): -1.0}, -w.final_goal_kwh[b, d]))
        flows.append({taken: 1.0, given: -1.0})
        last = held
    return flows


def early(hours: float, rows: int, k: int) -> float:
    """What a kWh pays for waiting until the row ``k``, so that no two plans cost the same."""
    return EARLY * k * min(1.0, 24 / (hours * rows))


def _less(terms: Terms) -> Terms:
    return {column: -value for column, value in terms.items()}


def broken(plant: Plant, w: Window, x: Unknowns[Floats]) -> dict[str, float]:
    """How much a plan breaks each rule, in kW or kWh. It works out every energy again from the powers."""
    hours, root, rows = plant.step_hours, np.sqrt(plant.battery_efficiency), range(w.buy.size)
    net = x.bought + x.over - x.sold
    worst: dict[str, float] = {}
    full: Floats = plant.charge_curve[0]
    admits: Floats = plant.charge_curve[1]

    def told(rule: str, *amounts: Floats) -> None:
        worst[rule] = max(float(amount.max(initial=0.0)) for amount in amounts)

    told("nothing is negative", *(-getattr(x, name) for name in Unknowns.__dataclass_fields__))
    told("balance", np.abs(net - (w.load_kw - w.pv_kw + x.wasted + x.charge - x.discharge + (x.taken - x.given).sum(-1))))
    stored: Floats = w.battery_kwh
    for k in rows:
        stored = plant.kept_charge * stored
        admitted = plant.battery_kw * np.interp(stored / plant.battery_capacity_kwh, full, admits)
        told(f"charge curve {k}", x.charge[k] - admitted)
        stored = stored + hours * (root * x.charge[k] - x.discharge[k] / root)
        told(f"battery {k}", stored - w.battery_full_kwh, w.battery_floor_kwh[k] - stored, np.abs(stored - x.stored[k]))
    told("inverter", x.charge - plant.battery_kw, x.discharge - plant.battery_kw)
    told("charger", x.taken - w.device_high_kw, x.given - w.device_export_kw)
    told("charger that starts", np.minimum(x.taken, w.device_least_kw - x.taken))
    held, capacity = w.device_kwh, plant.device_capacity_kwh
    for k in rows:
        flowed = hours * (plant.device_efficiency * x.taken[k] - x.given[k] / plant.device_efficiency)
        held = np.where(np.isnan(w.arrival_kwh[k]), held, w.arrival_kwh[k]) + flowed
        asked = np.where(w.departs[k], np.minimum(w.goal_kwh[k], capacity), w.final_goal_kwh if k == rows[-1] else 0.0)
        told(f"device {k}", *(part * w.plugged[k] for part in (held - capacity, -held, asked - held - x.missing[k])))
    told("limits", x.bought - w.home_import_kw, x.sold - w.home_export_kw, net.sum(-1) - x.excess - w.community_import_kw)
    told("exports", -net.sum(-1) - w.community_export_kw)
    told("sun", x.wasted - w.pv_kw)
    told("peak", net - np.take_along_axis(x.peak, w.period[:, None], 0), w.least_peak_kw - x.peak)
    return worst
