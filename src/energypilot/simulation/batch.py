"""Many communities at once on the compiled kernel."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.contracts.control import BatteryView, DeviceView, Forecaster, Order, View
from energypilot.contracts.safety import PowerLimits
from energypilot.contracts.scenario import DeviceSessions, ScenarioBank
from energypilot.contracts.simulation import CommunityState, Flows, Start
from energypilot.simulation.kernel import (
    ROUNDING_KW,
    Energies,
    Equipment,
    battery_extremes,
    charge_since_arrival,
    interpolate,
    move_communities,
)


class BatchSimulator:
    """Copies of the communities of a bank, each on its own scenario and row. Nothing here is drawn at random."""

    def __init__(self, bank: ScenarioBank, forecaster: Forecaster, copies: int) -> None:
        if bank.faults is not None:
            raise ValueError(f"the bank {bank.name!r} has faults, and this simulator does not know them yet")
        if np.isnan(bank.devices.arrival_kwh[_openings(bank.devices)]).any():
            raise ValueError(f"the bank {bank.name!r} has sessions that do not say with how much energy the device comes")
        homes, devices = bank.devices.capacity_kwh.shape[1:]
        self._bank = bank
        self._forecaster = forecaster
        self._equipment = _equipment(bank)
        self._full_power_efficiency = interpolate(bank.batteries.efficiency_curve, 1.0)
        self._state = CommunityState(
            scenario=np.zeros(copies, np.int64),
            row=np.full(copies, bank.first_row[0]),
            battery_kwh=np.zeros((copies, homes)),
            battery_full_kwh=np.zeros((copies, homes)),
            device_kwh=np.zeros((copies, homes, devices)),
            net_kw=np.zeros((copies, homes)),
            peak_kw=np.zeros((copies, homes)),
        )

    @property
    def bank(self) -> ScenarioBank:
        return self._bank

    @property
    def state(self) -> CommunityState:
        return self._state

    def place(self, copies: Ints, start: Start) -> None:
        """Move the given copies to a new beginning and leave the others alone.

        A device that is already plugged in has been charging flat out since it came, up to what was asked for. So the
        control that takes over never pays for the time it was not there.
        """
        state, bank, g = self._state, self._bank, start.scenario
        t = bank.first_row[g] if start.row is None else start.row
        if ((t < bank.first_row[g]) | (t >= bank.last_row[g])).any():
            raise ValueError("a copy has to begin at a row of its scenario, from first_row up to last_row - 1")
        state.scenario[copies] = g
        state.row[copies] = t
        state.battery_kwh[copies] = bank.batteries.start_kwh[g] if start.battery_kwh is None else start.battery_kwh
        state.battery_full_kwh[copies] = bank.batteries.capacity_kwh[g]
        demand = bank.series.load_kw[g, t - 1] - bank.series.pv_kw[g, t - 1]
        state.net_kw[copies] = np.where(bank.series.grid_up[g, t - 1], demand, 0.0)
        state.peak_kw[copies] = 0.0 if start.peak_kw is None else start.peak_kw
        held = np.zeros((copies.size, *state.device_kwh.shape[1:]))
        sessions = bank.devices
        charge_since_arrival(self._equipment, bank.step_hours, sessions.arrival_kwh, sessions.target_kwh, g, t, held)
        state.device_kwh[copies] = held

    def view(self) -> View:
        state, bank, series = self._state, self._bank, self._bank.series
        batteries, devices = bank.batteries, bank.devices
        g, t = state.scenario.copy(), state.row.copy()
        return View(
            step_hours=bank.step_hours,
            scenario=g,
            row=t,
            hour_of_day=series.hour_of_day[g, t],
            day_of_week=series.day_of_week[g, t],
            day_of_year=series.day_of_year[g, t],
            buy=series.buy[g, t],
            sell=series.sell[g, t],
            last_load_kw=series.load_kw[g, t - 1],
            last_pv_kw=series.pv_kw[g, t - 1],
            last_net_kw=state.net_kw.copy(),
            last_co2_kg=series.co2_kg[g, t - 1],
            last_outdoor_c=series.outdoor_c[g, t - 1],
            peak_kw=state.peak_kw.copy(),
            peak_price=bank.peak_price[g],
            peak_floor_kw=bank.peak_floor_kw[g],
            peak_share=bank.peak_share[g],
            period_rows_left=series.period_rows_left[g, t],
            batteries=BatteryView(
                stored_kwh=state.battery_kwh.copy(),
                floor_kwh=(1.0 - batteries.usable_fraction) * batteries.capacity_kwh[g],
                full_kwh=state.battery_full_kwh.copy(),
                power_kw=batteries.power_kw[g],
                efficiency=self._full_power_efficiency * batteries.efficiency_scale[g],
                wear_price=batteries.wear_price[g],
            ),
            devices=DeviceView(
                plugged=devices.plugged[g, t],
                stored_kwh=state.device_kwh.copy(),
                target_kwh=devices.target_kwh[g, t],
                capacity_kwh=devices.capacity_kwh[g],
                rows_left=devices.declared_rows[g, t],
                import_kw=devices.import_kw[g],
                export_kw=devices.export_kw[g],
                least_kw=devices.least_kw[g],
                efficiency=devices.efficiency[g],
            ),
            home_import_kw=series.home_import_kw[g, t],
            home_export_kw=series.home_export_kw[g, t],
            community_import_kw=series.community_import_kw[g, t],
            community_export_kw=series.community_export_kw[g, t],
            forecaster=self._forecaster,
        )

    def request(self, order: Order) -> Floats:
        """Power of every unit after following the meter. Does not change the state.

        It is what the equipment would do by itself, with nobody watching the limits of the connection. A device takes or
        gives what it can, and the battery covers what is left with the energy it has. If it offered more, it would hide
        what the devices ask for above those limits. Only a charge on purpose, with a floor above zero, counts whole even if
        it does not fit. An order that is not a number moves nothing.
        """
        devices, g = self._bank.devices, self._state.scenario
        low, high = self._extremes()
        device = np.clip(np.where(np.isnan(order.device_kw), 0.0, order.device_kw), low[..., 1:], high[..., 1:])
        starts = (device <= 0.0) | (device >= devices.least_kw[g] - ROUNDING_KW)
        device = np.where(starts, device, 0.0)
        balance = np.clip(-(self._demand() + device.sum(-1)), low[..., 0], high[..., 0])
        battery = np.clip(balance, order.battery_low_kw, order.battery_high_kw)
        battery = np.clip(np.where(np.isnan(battery), 0.0, battery), low[..., 0], self._bank.batteries.power_kw[g])
        return np.concatenate([battery[..., None], device], -1)

    def limits(self) -> PowerLimits:
        state, bank, series, devices = self._state, self._bank, self._bank.series, self._bank.devices
        g, t, hours = state.scenario, state.row, bank.step_hours
        low, high = self._extremes()

        held, efficiency = state.device_kwh, devices.efficiency[g]
        rows_after = np.maximum(devices.declared_rows[g, t] - 1, 0)
        due = devices.target_kwh[g, t] - rows_after * devices.import_kw[g] * efficiency * hours  # to be stored after this row
        needed = np.where(due > held, (due - held) / efficiency, (np.maximum(due, 0.0) - held) * efficiency) / hours
        needed = np.where(needed > ROUNDING_KW, np.maximum(needed, devices.least_kw[g]), needed)

        demand = self._demand()
        return PowerLimits(
            unit_low_kw=low,
            unit_high_kw=high,
            deadline_low_kw=np.where(devices.plugged[g, t], np.clip(needed, low[..., 1:], high[..., 1:]), 0.0),
            home_low_kw=-series.home_export_kw[g, t] - demand,
            home_high_kw=series.home_import_kw[g, t] - demand,
            community_low_kw=-series.community_export_kw[g, t] - demand.sum(-1),
            community_high_kw=series.community_import_kw[g, t] - demand.sum(-1),
        )

    def advance(self, order: Order, power_kw: Floats) -> Flows:
        if np.isnan(power_kw).any():
            raise ValueError("a power to execute is not a number: the safety layer has to return one for every unit")
        state, bank, series, devices = self._state, self._bank, self._bank.series, self._bank.devices
        g, t, hours = state.scenario.copy(), state.row.copy(), bank.step_hours
        live = np.asarray(t < bank.last_row[g], np.bool_)
        moving = np.flatnonzero(live)
        flowed = np.zeros(power_kw.shape)
        move_communities(self._equipment, hours, moving, g, t, _compact(power_kw), self._energies(), flowed)
        meter = self._demand() + flowed.sum(-1)
        up = series.grid_up[g, t]
        net = np.where(up, meter, 0.0)
        departed = devices.departs[g, t] & live[:, None, None]
        target, reachable = devices.target_kwh[g, t], devices.reachable_kwh[g, t]
        flows = Flows(
            step_hours=hours,
            scenario=g,
            row=t,
            live=live,
            load_kw=series.load_kw[g, t],
            pv_kw=series.pv_kw[g, t],
            unit_kw=flowed,
            net_kw=net,
            unserved_kwh=np.where(up, 0.0, np.maximum(meter, 0.0) * hours),
            battery_kwh=state.battery_kwh.copy(),
            battery_full_kwh=state.battery_full_kwh.copy(),
            device_kwh=state.device_kwh.copy(),
            departed=departed,
            missing_kwh=np.where(departed, np.maximum(np.minimum(target, reachable) - state.device_kwh, 0.0), 0.0),
            impossible_kwh=np.where(departed, np.maximum(target - reachable, 0.0), 0.0),
            net_before_kw=state.net_kw.copy(),
            peak_before_kw=state.peak_kw.copy(),
            buy=series.buy[g, t],
            sell=series.sell[g, t],
            co2_kg=series.co2_kg[g, t],
            home_import_kw=series.home_import_kw[g, t],
            community_import_kw=series.community_import_kw[g, t],
        )
        self._go_on(moving, net)
        return flows

    def _energies(self) -> Energies:
        """The same arrays of the state, so that the kernel moves them in place."""
        return Energies(self._state.battery_kwh, self._state.battery_full_kwh, self._state.device_kwh)

    def _extremes(self) -> tuple[Floats, Floats]:
        """Least and most power of every unit in this row, [N, B, U], with the energy that each one holds."""
        state, devices, hours = self._state, self._bank.devices, self._bank.step_hours
        g, held = state.scenario, state.device_kwh
        copies, homes, kinds = held.shape
        low, high = np.zeros((copies, homes, 1 + kinds)), np.zeros((copies, homes, 1 + kinds))
        battery_extremes(self._equipment, hours, g, self._energies(), low, high)

        here, efficiency = devices.plugged[g, state.row], devices.efficiency[g]
        most = np.clip((devices.capacity_kwh[g] - held) / (efficiency * hours), 0.0, devices.import_kw[g])
        low[..., 1:] = np.where(here, -np.minimum(devices.export_kw[g], held * efficiency / hours), 0.0)
        high[..., 1:] = np.where(here & (most >= devices.least_kw[g] - ROUNDING_KW), most, 0.0)
        return low, high

    def _demand(self) -> Floats:
        """Load minus sun of the row being decided, [N, B]. Only the equipment knows it."""
        series, g, t = self._bank.series, self._state.scenario, self._state.row
        return series.load_kw[g, t] - series.pv_kw[g, t]

    def _go_on(self, copies: Ints, net: Floats) -> None:
        """Leave the given copies at the start of their next row, with the devices that will be there."""
        state, devices = self._state, self._bank.devices
        last_of_period = self._bank.series.period_rows_left[state.scenario, state.row] <= 1
        peak = np.where(last_of_period[:, None], 0.0, np.maximum(state.peak_kw, net))
        state.net_kw[copies] = net[copies]
        state.peak_kw[copies] = peak[copies]
        state.row[copies] += 1
        g, t = state.scenario[copies], state.row[copies]
        brought = devices.arrival_kwh[g, t]
        held = np.where(np.isnan(brought), state.device_kwh[copies], brought)
        state.device_kwh[copies] = np.where(devices.plugged[g, t], held, 0.0)


def _openings(devices: DeviceSessions) -> Bools:
    """First row of every session, [G, T, B, D]."""
    stays = np.zeros_like(devices.plugged)
    stays[:, 1:] = devices.plugged[:, :-1] & ~devices.departs[:, :-1]
    return np.asarray(devices.plugged & ~stays, np.bool_)


def _equipment(bank: ScenarioBank) -> Equipment:
    batteries, devices = bank.batteries, bank.devices
    return Equipment(
        battery_capacity_kwh=_compact(batteries.capacity_kwh),
        battery_power_kw=_compact(batteries.power_kw),
        efficiency_scale=_compact(batteries.efficiency_scale),
        usable_fraction=batteries.usable_fraction,
        capacity_loss=batteries.capacity_loss,
        kept_charge=(1.0 - batteries.self_discharge_per_hour) ** bank.step_hours,
        efficiency_curve=_compact(batteries.efficiency_curve),
        charge_curve=_compact(batteries.charge_curve),
        discharge_curve=_compact(batteries.discharge_curve),
        device_capacity_kwh=_compact(devices.capacity_kwh),
        device_import_kw=_compact(devices.import_kw),
        device_export_kw=_compact(devices.export_kw),
        device_least_kw=_compact(devices.least_kw),
        device_efficiency=_compact(devices.efficiency),
        plugged=_compact(devices.plugged),
    )


def _compact[Scalar: np.generic](values: NDArray[Scalar]) -> NDArray[Scalar]:
    """The same array with the memory layout the kernel is compiled for. With any other, numba would compile it again."""
    same: Any = np.require(values, requirements=["C", "W"])
    return same
