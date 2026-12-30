"""The linear problem of one community: the cheapest use of its batteries and devices in the next rows.

The predictive control solves it in every row, and the bound ``window-lp`` once for a whole window. The matrix depends only
on the equipment. From one row to the next only prices and bounds change, so the solver goes on from its last solution.
``docs/control-predictivo.md`` writes the problem with these same names and says what it leaves out.

Axes: H rows, B homes, D devices of a home, P billing periods, K lines of the charge curve.
"""

from collections.abc import Callable
from dataclasses import dataclass, fields
from math import prod
from typing import Any

import numpy as np

from energypilot.contracts.arrays import Bools, Floats, Ints

WATT = 1e-3  # in kW; the solver rounds, and less than this is nothing
EARLY = 1e-5  # money for each kWh and row of waiting: among plans that cost the same, the one that acts first


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Plant:
    """The equipment of the community. It decides the matrix."""

    step_hours: float
    battery_kw: Floats  # [B]
    battery_efficiency: Floats  # [B] round trip, the same at any power
    battery_capacity_kwh: Floats  # [B]
    kept_charge: float  # part of its energy that a battery still has after standing still for one row
    charge_curve: Floats  # [2, K + 1] state of charge and admitted part of the power, concave
    device_capacity_kwh: Floats  # [B, D]
    device_efficiency: Floats  # [B, D] from the meter to the device, one way


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Window:
    """What the next H rows bring. It decides prices and bounds."""

    load_kw: Floats  # [H, B]
    pv_kw: Floats  # [H, B]
    buy: Floats  # [H]
    sell: Floats  # [H]
    wear_price: Floats  # [B]
    final_price: float  # worth of each kWh that is left in a battery
    peak_price: float  # of each kW, in every billing period
    period: Ints  # [H] billing period of each row: 0 is the one of now
    least_peak_kw: Floats  # [P, B] peak that each period already pays
    home_import_kw: Floats  # [H, B]
    home_export_kw: Floats  # [H, B]
    community_import_kw: Floats  # [H]
    community_export_kw: Floats  # [H]
    battery_kwh: Floats  # [B] at the start
    battery_floor_kwh: Floats  # [H, B]
    battery_full_kwh: Floats  # [B]
    device_kwh: Floats  # [B, D] at the start, in those that are plugged in
    device_least_kw: Floats  # [B, D] with less than this a charger does not start
    device_high_kw: Floats  # [H, B, D] most that a device may take, 0 if it is not plugged in
    device_export_kw: Floats  # [H, B, D] most that it may give back
    plugged: Bools  # [H, B, D]
    departs: Bools  # [H, B, D]
    arrival_kwh: Floats  # [H, B, D] NaN except where a new session starts
    goal_kwh: Floats  # [H, B, D] energy to have at departure
    final_goal_kwh: Floats  # [B, D] energy to have after the last row, for those that stay


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Unknowns[T]:
    """What the solver decides, all of it zero or more. T is an array: of values, or of the columns where they are."""

    charge: T  # [H, B] kW that enter a battery
    discharge: T  # [H, B] kW that leave it
    stored: T  # [H, B] kWh in the battery at the end of the row
    bought: T  # [H, B] kW, up to the limit of the home
    over: T  # [H, B] kW bought above that limit
    sold: T  # [H, B] kW
    wasted: T  # [H, B] kW of sun that nobody uses, because it cannot be sold either
    taken: T  # [H, B, D] kW that enter a device
    given: T  # [H, B, D] kW that a device gives back
    held: T  # [H, B, D] kWh at the start of the next row: in the last one of a stay, those of the next device to come
    missing: T  # [H, B, D] kWh that a device lacks when it leaves
    peak: T  # [P, B] kW
    excess: T  # [H] kW above the limit of the community

    @staticmethod
    def of[S](make: Callable[[str], S]) -> "Unknowns[S]":
        return Unknowns(**{field.name: make(field.name) for field in fields(Unknowns)})


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Solution:
    cost: float  # what the solver minimises
    x: Unknowns[Floats]

    @property
    def battery_kw(self) -> Floats:
        """[H, B] positive when it charges."""
        return self.x.charge - self.x.discharge

    @property
    def device_kw(self) -> Floats:
        """[H, B, D]"""
        return self.x.taken - self.x.given

    @property
    def net_kw(self) -> Floats:
        """[H, B] what the meter of every home reads."""
        return self.x.bought + self.x.over - self.x.sold


class Program:
    """One community and a number of rows. It remembers its last solution, so every community needs its own."""

    def __init__(
        self,
        plant: Plant,
        *,
        rows: int,
        periods: int,
        missing_price: float,
        excess_price: float,
        most_iterations: int | None = None,
    ) -> None:
        # Loading the solver takes a while, and `energypilot --help` does not need it.
        import highspy

        homes, devices = plant.device_capacity_kwh.shape
        self._plant, self._missing_price, self._excess_price = plant, missing_price, excess_price
        power = np.where(plant.battery_capacity_kwh > 0, plant.battery_kw, 0.0)
        level, slope = _lines_above(plant.charge_curve)
        self._most_kw = power[:, None] * level  # [B, K] what the battery admits if it is empty
        per_kwh = np.divide(power, plant.battery_capacity_kwh, out=np.zeros(homes), where=plant.battery_capacity_kwh > 0)
        self._less_kw = per_kwh[:, None] * slope * plant.kept_charge  # [B, K] and for each kWh it had at the end of the last row
        self._battery_kw = power

        by_home, by_device = (rows, homes), (rows, homes, devices)
        shapes = dict.fromkeys(("taken", "given", "held", "missing"), by_device) | {"peak": (periods, homes), "excess": (rows,)}
        self._x, self._columns = _numbered({field.name: shapes.get(field.name, by_home) for field in fields(Unknowns)})
        self._at = Unknowns.of(self._x.__getitem__)
        self._row, self._rows = _numbered(
            {
                "balance": by_home,
                "battery": by_home,
                "curve": (rows, homes, slope.size),
                "device": by_device,
                "peak": (rows, homes, periods),
                "community": (rows,),
            }
        )
        start, index, value = self._matrix()
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = self._columns, self._rows
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = (np.zeros(self._columns) for _ in range(3))
        lp.row_lower_, lp.row_upper_ = (np.zeros(self._rows) for _ in range(2))
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = start, index, value
        self._optimal = highspy.HighsModelStatus.kOptimal
        self._solver: Any = highspy.Highs()  # its type stubs do not know all of its methods
        options: dict[str, Any] = {"output_flag": False, "threads": 1, "solver": "simplex"}
        for name, chosen in (options | ({"simplex_iteration_limit": most_iterations} if most_iterations else {})).items():
            self._solver.setOptionValue(name, chosen)
        self._solver.passModel(lp)

    def _matrix(self) -> tuple[Ints, Ints, Floats]:
        """The coefficients of every row, by columns: where each column starts, and the row and the value of its entries."""
        x, row, plant, entries = self._at, self._row, self._plant, list[tuple[Any, ...]]()

        def add(rows: Ints, columns: Ints, value: Floats | float) -> None:
            entries.append(tuple(part.ravel() for part in np.broadcast_arrays(rows, columns, value)))

        meter = ((x.bought, 1.0), (x.over, 1.0), (x.sold, -1.0))
        for columns, sign in (*meter, (x.wasted, -1.0), (x.charge, -1.0), (x.discharge, 1.0)):
            add(row["balance"], columns, sign)
        add(row["balance"][..., None], x.taken, -1.0)
        add(row["balance"][..., None], x.given, 1.0)

        hours, root = plant.step_hours, np.sqrt(plant.battery_efficiency)
        add(row["battery"], x.stored, 1.0)
        add(row["battery"][1:], x.stored[:-1], -plant.kept_charge)
        add(row["battery"], x.charge, -hours * root)
        add(row["battery"], x.discharge, hours / root)
        add(row["curve"], x.charge[..., None], 1.0)
        add(row["curve"][1:], x.stored[:-1, :, None], -self._less_kw)

        add(row["device"], x.held, 1.0)
        add(row["device"][1:], x.held[:-1], -1.0)
        add(row["device"], x.taken, -hours * plant.device_efficiency)
        add(row["device"], x.given, hours / plant.device_efficiency)
        add(row["device"], x.missing, -1.0)

        for columns, sign in meter:
            add(row["peak"], columns[..., None], sign)
            add(row["community"][:, None], columns, sign)
        add(row["peak"], x.peak.T, -1.0)
        add(row["community"], x.excess, -1.0)

        rows, columns, values = (np.concatenate(parts) for parts in zip(*entries, strict=True))
        order = np.lexsort((rows, columns))
        return np.searchsorted(columns[order], np.arange(self._columns + 1)), rows[order], values[order]

    def solve(self, window: Window) -> Solution | None:
        """The cheapest plan that finds. None if the solver gives up, or if something in the window is not a number.

        A linear problem cannot say that a charger gives nothing or its least power. So, while some row falls in between, those
        rows are set to one or the other and the rest is solved again. Every pass has fewer rows left.
        """
        if (window.sell > window.buy).any():
            raise ValueError("a sold kWh is worth more than a bought one: buying to sell would never end")
        cost, (low, high), sides = self._costs(window), self._bounds(window), self._sides(window)
        if any(np.isnan(part).any() for part in (cost, low, high, *sides)):
            return None  # the solver would keep the last numbers and answer another question
        self._solver.changeColsCost(self._columns, np.arange(self._columns, dtype=np.int32), cost)
        self._solver.changeRowsBounds(self._rows, np.arange(self._rows, dtype=np.int32), *sides)
        least, column = window.device_least_kw, self._at.taken
        while (values := self._cheapest(low, high)) is not None:
            taken = values[column]
            weak = np.asarray((taken > WATT) & (taken < least - WATT), np.bool_)
            if not weak.any():
                values[column] = np.where(taken > WATT, np.maximum(taken, least), 0.0)
                cost = self._solver.getInfo().objective_function_value
                return Solution(cost=cost, x=Unknowns.of(lambda name, found=values: found[self._x[name]]))
            on = self._started(window, taken, weak, low[column] > 0)
            low[column] = np.where(on, least, low[column])
            high[column] = np.where(weak & ~on, 0.0, high[column])
        return None

    def _cheapest(self, low: Floats, high: Floats) -> Floats | None:
        """The best value of every column between these bounds, from the last solution on."""
        self._solver.changeColsBounds(self._columns, np.arange(self._columns, dtype=np.int32), low, high)
        self._solver.run()
        if self._solver.getModelStatus() == self._optimal:
            return np.array(self._solver.getSolution().col_value)
        self._solver.clearSolver()
        return None

    def _started(self, w: Window, taken: Floats, weak: Bools, already: Bools) -> Bools:
        """The weak rows where the charger starts: in every stay, as many as their energy fills, and the strongest first."""
        plant, on = self._plant, np.zeros_like(weak)
        leaves, _ = stays(w)
        stay = np.cumsum(leaves, 0) - leaves
        for b, d in np.argwhere(weak.any(0)).tolist():
            least, capacity = w.device_least_kw[b, d], plant.device_capacity_kwh[b, d]
            for s in np.unique(stay[weak[:, b, d], b, d]).tolist():
                here = np.flatnonzero((stay[:, b, d] == s) & w.plugged[:, b, d])
                rows, power = here[weak[here, b, d]], taken[here, b, d]
                many = round(power[weak[here, b, d]].sum() / least)
                if power.max() < least - WATT:
                    many = max(many, 1)  # nobody else can take that energy
                brought = w.arrival_kwh[here[0], b, d]
                room = capacity - (w.device_kwh[b, d] if np.isnan(brought) else brought)
                fit = int(room / (plant.step_hours * plant.device_efficiency[b, d] * least) + 1e-9)
                many = min(many, fit - np.count_nonzero(already[here, b, d]))
                on[rows[np.argsort(-taken[rows, b, d], kind="stable")[: max(many, 0)]], b, d] = True
        return on

    def _costs(self, w: Window) -> Floats:
        x, hours, cost = self._at, self._plant.step_hours, np.zeros(self._columns)
        # It grows more slowly in a window longer than a day, so that it never weighs more than at the end of a day.
        wait = EARLY * min(1.0, 24 / (hours * w.buy.size)) * np.arange(w.buy.size)[:, None]
        cost[x.charge] = cost[x.discharge] = hours * (w.wear_price + wait)
        cost[x.stored[-1]] = -w.final_price
        cost[x.bought] = hours * w.buy[:, None]
        cost[x.over] = hours * (w.buy[:, None] + self._excess_price)
        cost[x.sold] = -hours * w.sell[:, None]
        cost[x.taken] = hours * wait[..., None]
        cost[x.given] = hours * w.wear_price[:, None]
        cost[x.missing] = self._missing_price
        cost[x.peak] = w.peak_price
        cost[x.excess] = hours * self._excess_price
        return cost

    def _bounds(self, w: Window) -> tuple[Floats, Floats]:
        """The least and the most of every unknown."""
        x, plant = self._at, self._plant
        low, high = np.zeros(self._columns), np.full(self._columns, np.inf)
        high[x.charge] = high[x.discharge] = self._battery_kw
        low[x.stored], high[x.stored] = w.battery_floor_kwh, w.battery_full_kwh
        high[x.bought], high[x.sold] = w.home_import_kw, w.home_export_kw
        limited = np.isfinite(w.home_export_kw) | np.isfinite(w.community_export_kw)[:, None]
        high[x.wasted] = np.where(limited, np.maximum(np.maximum(w.pv_kw, w.pv_kw - w.load_kw), 0.0), 0.0)
        high[x.taken], high[x.given] = w.device_high_kw, w.device_export_kw
        low[x.peak] = w.least_peak_kw

        leaves, brought = stays(w)
        moves = w.plugged & ~leaves
        least = np.zeros(moves.shape)
        least[-1] = np.clip(w.final_goal_kwh, 0.0, plant.device_capacity_kwh)
        low[x.held] = np.where(moves, least, brought[1:])
        high[x.held] = np.where(moves, plant.device_capacity_kwh, brought[1:])
        may_miss = leaves.copy()
        may_miss[-1] |= w.plugged[-1]
        high[x.missing] = np.where(may_miss, np.inf, 0.0)
        return low, high

    def _sides(self, w: Window) -> tuple[Floats, Floats]:
        """The least and the most of every row."""
        row, plant = self._row, self._plant
        low, high = np.full(self._rows, -np.inf), np.full(self._rows, np.inf)
        low[row["balance"]] = high[row["balance"]] = w.load_kw - w.pv_kw
        low[row["battery"]] = high[row["battery"]] = 0.0
        low[row["battery"][0]] = high[row["battery"][0]] = plant.kept_charge * w.battery_kwh
        high[row["curve"]] = self._most_kw
        high[row["curve"][0]] += self._less_kw * w.battery_kwh[:, None]
        for p in range(len(w.least_peak_kw)):
            high[row["peak"][..., p]] = np.where(w.period == p, 0.0, np.inf)[:, None]
        low[row["community"]], high[row["community"]] = -w.community_export_kw, w.community_import_kw

        # What a device holds at the end of its stay goes with it. That row only asks it to be between the goal and what fits.
        leaves, brought = stays(w)
        capacity = plant.device_capacity_kwh
        low[row["device"]] = np.where(leaves, brought[1:] - capacity, 0.0)
        high[row["device"]] = np.where(leaves, brought[1:] - np.minimum(w.goal_kwh, capacity), 0.0)
        start = np.where(w.plugged[0], w.device_kwh, brought[0])
        low[row["device"][0]] += start
        high[row["device"][0]] += start
        return low, high


def _numbered(shapes: dict[str, tuple[int, ...]]) -> tuple[dict[str, Ints], int]:
    """Consecutive numbers for the elements of several arrays, and how many there are."""
    found: dict[str, Ints] = {}
    total = 0
    for name, shape in shapes.items():
        found[name] = np.arange(total, total + prod(shape)).reshape(shape)
        total += prod(shape)
    return found, total


def _lines_above(curve: Floats) -> tuple[Floats, Floats]:
    """Level at zero and slope of the lines that make the curve, without those that ask for less than the full power."""
    slope = np.diff(curve[1]) / np.diff(curve[0])
    if (np.diff(slope) > 0).any():
        raise ValueError("the charge curve of a battery has to be concave, or the linear problem would forbid what is possible")
    level = curve[1, :-1] - slope * curve[0, :-1]
    binds = np.minimum(level, level + slope) < 1.0
    return level[binds], slope[binds]


def stays(w: Window) -> tuple[Bools, Floats]:
    """The last row of every stay, [H, B, D], and what the next device to come from each row on brings, [H + 1, B, D]."""
    comes = ~np.isnan(w.arrival_kwh)
    leaves = w.departs.copy()
    leaves[:-1] |= ~w.plugged[1:] | comes[1:]
    brought = np.zeros((comes.shape[0] + 1, *comes.shape[1:]))
    for k in reversed(range(comes.shape[0])):
        brought[k] = np.where(comes[k], w.arrival_kwh[k], brought[k + 1])
    return np.asarray(leaves & w.plugged, np.bool_), brought
