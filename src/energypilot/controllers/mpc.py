"""Predictive control: in every row, the cheapest plan for the next day with the forecast it is given. Only its first row is done.

``_program.py`` has the linear problem of each community. Here is what goes into it and what is asked from the equipment.
"""

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.contracts.control import Controller, Order, Outlook, View
from energypilot.controllers._program import WATT, Plant, Program, Solution, Window
from energypilot.controllers.self_consumption import SelfConsumption, SelfConsumptionSettings
from energypilot.registry import Component, Settings

LOG = logging.getLogger(__name__)


class MpcSettings(Settings):
    horizon_hours: PositiveInt = 24
    final_value: NonNegativeFloat = 0.9  # worth of a kWh left in a battery, as a part of the median price
    missing_price: PositiveFloat = 5.0  # for each kWh that a device lacks when it leaves
    excess_price: PositiveFloat = 10.0  # for each kWh above a limit: dearer, so that a car waits before a limit is broken
    output: Literal["follow", "power"] = "follow"  # above the planned power the battery follows its meter, or does just that
    charge_curve: tuple[tuple[float, float], ...] = ((0.0, 1.0), (0.8, 1.0), (1.0, 0.2))  # of the battery: how full, and what
    most_iterations: PositiveInt = 100_000  # a plan takes some hundreds; with more than this, the solver is lost


@dataclass(slots=True)
class _Seat:
    """What the control remembers of one community."""

    program: Program
    plan: Solution | None = None
    plugged: Bools | None = None  # [H, B, D] who the last plan knew about
    age: int = 0  # rows since the last plan
    failures: int = 0
    overlaps: int = 0


class Mpc:
    name = "mpc"
    causal = True  # it only knows of the future what its forecast says

    def __init__(self, settings: MpcSettings) -> None:
        self._settings = settings
        self._spare = SelfConsumption(SelfConsumptionSettings())
        self._seats: dict[int, _Seat] = {}

    @property
    def failures(self) -> Ints:
        """[N] decisions of each copy that the solver left without a plan, since the copy began."""
        return np.array([self._seats[n].failures for n in sorted(self._seats)], np.int64)

    @property
    def overlaps(self) -> Ints:
        """[N] rows in which the plan of each copy made a battery charge and discharge at the same time."""
        return np.array([self._seats[n].overlaps for n in sorted(self._seats)], np.int64)

    def reset(self, copies: Ints, seed: int) -> None:
        for n in copies.tolist():
            self._seats.pop(n, None)

    def act(self, view: View) -> Order:
        ahead = view.outlook(round(self._settings.horizon_hours / view.step_hours))
        spare = self._spare.act(view)
        low, high, device = (np.array(part) for part in (spare.battery_low_kw, spare.battery_high_kw, spare.device_kw))
        for n in range(view.row.size):
            if n not in self._seats:
                self._seats[n] = _Seat(self._program(view, n, ahead.buy.shape[1]))
            plan = self._plan(self._seats[n], view, ahead, n)
            if plan is not None:
                low[n], high[n], device[n] = self._row_of(plan, self._seats[n].age, view, n)
        return Order(battery_low_kw=low, battery_high_kw=high, device_kw=device, trusted=spare.trusted)

    def _program(self, view: View, n: int, rows: int) -> Program:
        s = self._settings
        return Program(
            plant_of(view, n, s),
            rows=rows,
            periods=2,
            missing_price=s.missing_price,
            excess_price=s.excess_price,
            most_iterations=s.most_iterations,
        )

    def _plan(self, seat: _Seat, view: View, ahead: Outlook, n: int) -> Solution | None:
        """A plan for this row, new or old. None if there is no one that knows who is plugged in."""
        window = window_of(view, ahead, n, self._settings)
        found = seat.program.solve(window)
        if found is not None:
            seat.plan, seat.plugged, seat.age = found, window.plugged, 0
            seat.overlaps += int((np.minimum(found.x.charge[0], found.x.discharge[0]) > WATT).sum())
            return found
        seat.failures += 1
        seat.age += 1
        useful = (
            seat.plugged is not None
            and seat.age < len(seat.plugged)
            and np.array_equal(seat.plugged[seat.age], view.devices.plugged[n])
        )
        told = "the last plan" if useful else "self-consumption"
        LOG.warning("community %d, row %d: the solver found no plan, so it goes on with %s", n, view.row[n], told)
        return seat.plan if useful else None

    def _row_of(self, plan: Solution, age: int, view: View, n: int) -> tuple[Floats, Floats, Floats]:
        """Floor and ceiling of the batteries [B] and power of the devices [B, D] in the row of the plan that is now."""
        device = view.devices
        most: Floats = view.batteries.power_kw[n]
        power: Floats = np.clip(plan.battery_kw[age], -most, most)
        # Where the plan still buys although the battery could give more, it is keeping that energy, or charging, on purpose.
        saves: Bools = (plan.net_kw[age] > WATT) & (power > WATT - most)
        low, high = (power, power) if self._settings.output == "power" else (np.where(saves, power, -most), most)
        asked = np.where(np.abs(plan.device_kw[age]) > WATT, plan.device_kw[age], 0.0)
        return low, high, np.where(device.plugged[n], np.clip(asked, -device.export_kw[n], device.import_kw[n]), 0.0)


def plant_of(view: View, n: int, settings: MpcSettings) -> Plant:
    """The equipment of the community ``n``. The view says nothing of the charge curve of its batteries."""
    battery, device = view.batteries, view.devices
    return Plant(
        step_hours=view.step_hours,
        battery_kw=battery.power_kw[n],
        battery_efficiency=battery.efficiency[n],
        battery_capacity_kwh=battery.full_kwh[n],
        kept_charge=1.0,
        charge_curve=np.array(settings.charge_curve).T,
        device_capacity_kwh=device.capacity_kwh[n],
        device_efficiency=device.efficiency[n],
    )


def window_of(view: View, ahead: Outlook, n: int, settings: MpcSettings) -> Window:
    """What the community ``n`` can know of its next rows."""
    battery, device, h = view.batteries, view.devices, ahead.buy.shape[1]
    by_home, turn = (h, battery.power_kw.shape[1]), int(view.period_rows_left[n])
    plugged, departs, arrival, target = (
        np.moveaxis(part[n], -1, 0) for part in (ahead.plugged, ahead.departs, ahead.arrival_kwh, ahead.target_kwh)
    )
    # Who is here now and does not leave in time still has to be able to get what it asked for after the horizon.
    after = np.maximum(device.rows_left[n] - h, 0) * view.step_hours * device.efficiency[n] * device.import_kw[n]
    stays = plugged.all(0) & ~departs.any(0) & np.isnan(arrival).all(0)
    return Window(
        load_kw=ahead.load_kw[n].T,
        pv_kw=ahead.pv_kw[n].T,
        buy=ahead.buy[n],
        sell=ahead.sell[n],
        wear_price=battery.wear_price[n],
        final_price=settings.final_value * float(np.median(ahead.buy[n])),
        peak_price=float(view.peak_price[n] * view.peak_share[n]),
        period=np.repeat([0, 1], [min(turn, h), max(h - turn, 0)]),
        least_peak_kw=np.stack([np.maximum(view.peak_kw[n], view.peak_floor_kw[n]), np.full(by_home[1], view.peak_floor_kw[n])]),
        home_import_kw=np.broadcast_to(view.home_import_kw[n], by_home),
        home_export_kw=np.broadcast_to(view.home_export_kw[n], by_home),
        community_import_kw=np.full(h, view.community_import_kw[n]),
        community_export_kw=np.full(h, view.community_export_kw[n]),
        battery_kwh=battery.stored_kwh[n],
        battery_floor_kwh=np.broadcast_to(np.minimum(battery.floor_kwh[n], battery.stored_kwh[n]), by_home),
        battery_full_kwh=battery.full_kwh[n],
        device_kwh=device.stored_kwh[n],
        device_least_kw=device.least_kw[n],
        device_high_kw=device.import_kw[n] * plugged,
        device_export_kw=device.export_kw[n] * plugged,
        plugged=plugged,
        departs=departs,
        arrival_kwh=arrival,
        goal_kwh=target,
        final_goal_kwh=np.where(stays, device.target_kwh[n] - after, 0.0),
    )


COMPONENT = Component("mpc", MpcSettings, Mpc)
_contract: type[Controller] = Mpc
