"""The linear problem of the predictive control for the whole window at once, with everything that will happen known."""

from dataclasses import replace

import numpy as np
from pydantic import PositiveFloat

from energypilot.contracts.arrays import Bools, Floats
from energypilot.contracts.control import Oracle, Plan, View
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Start
from energypilot.controllers._program import WATT, Plant, Program, Solution, Window, stays
from energypilot.registry import Component, Settings


class WindowLpSettings(Settings):
    missing_price: PositiveFloat = 5.0  # for each kWh that a device lacks when it leaves
    excess_price: PositiveFloat = 10.0  # for each kWh above a limit


class WindowLp:
    name = "window-lp"

    def __init__(self, settings: WindowLpSettings) -> None:
        self._settings = settings

    def solve(self, bank: ScenarioBank) -> Plan:
        from energypilot.forecasting.perfect import Perfect
        from energypilot.simulation.batch import BatchSimulator

        # The simulator says what is there when each scenario begins, so that the plan starts where the control will.
        simulator = BatchSimulator(bank, Perfect(bank), len(bank.ids))
        everyone = np.arange(len(bank.ids))
        simulator.place(everyone, Start(scenario=everyone))
        view = simulator.view()
        shape = (*bank.series.load_kw.shape, 1 + len(bank.devices.kind))
        power, stored, objective = np.zeros(shape), np.zeros(shape), np.zeros(len(bank.ids))
        for g, name in enumerate(bank.ids):
            rows = slice(bank.first_row[g], bank.last_row[g])
            plant, window = _plant(bank, view, g), _window(bank, view, g)
            program = Program(
                plant,
                rows=window.buy.size,
                periods=len(window.least_peak_kw),
                missing_price=self._settings.missing_price,
                excess_price=self._settings.excess_price,
            )
            plan = _startable(program, plant, window, view.devices.least_kw[g])
            if plan is None:
                raise ArithmeticError(f"the solver found no plan for the scenario {name!r}")
            power[g, rows, :, 0], power[g, rows, :, 1:] = plan.battery_kw, plan.device_kw
            stored[g, rows, :, 0], stored[g, rows, :, 1:] = plan.x.stored, _held(plant, window, plan)
            objective[g] = _money(plant, window, plan)
        return Plan(power_kw=power, stored_kwh=stored, objective=objective)


def _startable(program: Program, plant: Plant, w: Window, least_kw: Floats) -> Solution | None:
    """The plan when no charger is asked for less than its least power, with which it would not start.

    The linear problem does not know about that gap. So each pass says on or off for the rows that fell into it, and solves
    the rest again. There are fewer rows left in every pass, so this ends.
    """
    while (plan := program.solve(w)) is not None:
        taken = plan.x.taken
        weak = np.asarray((taken > WATT) & (taken < least_kw - WATT), np.bool_)
        if not weak.any():
            return replace(plan, x=replace(plan.x, taken=np.where(taken > WATT, np.maximum(taken, least_kw), 0.0)))
        on = _switched_on(plant, w, taken, weak, least_kw)
        w = replace(
            w,
            device_low_kw=np.where(on, least_kw, w.device_low_kw),
            device_high_kw=np.where(weak & ~on, 0.0, w.device_high_kw),
        )
    return None


def _switched_on(plant: Plant, w: Window, taken: Floats, weak: Bools, least_kw: Floats) -> Bools:
    """The weak rows that will charge at the least power or more: in every stay, as many as their energy fills, the strongest."""
    leaves, _ = stays(w)
    stay = np.cumsum(leaves, 0) - leaves
    on = np.zeros_like(weak)
    for b, d in np.argwhere(weak.any(0)).tolist():
        one = plant.step_hours * plant.device_efficiency[b, d] * least_kw[b, d]  # kWh of a row at the least power
        for s in np.unique(stay[weak[:, b, d], b, d]).tolist():
            here = np.flatnonzero((stay[:, b, d] == s) & w.plugged[:, b, d])
            rows = here[weak[here, b, d]]
            brought = w.arrival_kwh[here[0], b, d]
            start = w.device_kwh[b, d] if np.isnan(brought) else brought
            already = np.count_nonzero(w.device_low_kw[here, b, d])
            fit = int((plant.device_capacity_kwh[b, d] - start) / one + 1e-9) - already
            alone = already == 0 and taken[here, b, d].max() < least_kw[b, d] - WATT
            many = min(max(round(taken[rows, b, d].sum() / least_kw[b, d]), int(alone)), fit)
            on[rows[np.argsort(-taken[rows, b, d], kind="stable")[: max(many, 0)]], b, d] = True
    return on


def _plant(bank: ScenarioBank, view: View, g: int) -> Plant:
    battery, device = view.batteries, view.devices
    return Plant(
        step_hours=bank.step_hours,
        battery_kw=battery.power_kw[g],
        battery_efficiency=battery.efficiency[g],
        battery_capacity_kwh=battery.full_kwh[g],
        kept_charge=(1.0 - bank.batteries.self_discharge_per_hour) ** bank.step_hours,
        charge_curve=bank.batteries.charge_curve,
        device_capacity_kwh=device.capacity_kwh[g],
        device_efficiency=device.efficiency[g],
    )


def _window(bank: ScenarioBank, view: View, g: int) -> Window:
    rows, series, devices, battery = slice(bank.first_row[g], bank.last_row[g]), bank.series, bank.devices, view.batteries
    left = series.period_rows_left[g, rows]
    period = np.concatenate([[0], np.cumsum(np.diff(left) >= 0)])
    kept = (1.0 - bank.batteries.self_discharge_per_hour) ** bank.step_hours
    plugged = devices.plugged[g, rows]
    return Window(
        load_kw=series.load_kw[g, rows],
        pv_kw=series.pv_kw[g, rows],
        buy=series.buy[g, rows],
        sell=series.sell[g, rows],
        wear_price=battery.wear_price[g],
        final_price=float(series.buy[g, rows].mean()),  # what the bill counts for the energy that is left
        peak_price=float(bank.peak_price[g] * bank.peak_share[g]),
        period=period,
        least_peak_kw=np.full((period[-1] + 1, plugged.shape[1]), bank.peak_floor_kw[g]),
        home_import_kw=series.home_import_kw[g, rows],
        home_export_kw=series.home_export_kw[g, rows],
        community_import_kw=series.community_import_kw[g, rows],
        community_export_kw=series.community_export_kw[g, rows],
        battery_kwh=battery.stored_kwh[g],
        # A battery that stands still at its reserve goes slowly under it.
        battery_floor_kwh=np.minimum(battery.floor_kwh[g], battery.stored_kwh[g])
        * kept ** np.arange(1, period.size + 1)[:, None],
        battery_full_kwh=battery.full_kwh[g],
        device_kwh=view.devices.stored_kwh[g],
        device_low_kw=np.zeros(plugged.shape),
        device_high_kw=view.devices.import_kw[g] * plugged,
        device_export_kw=view.devices.export_kw[g] * plugged,
        plugged=plugged,
        departs=devices.departs[g, rows],
        arrival_kwh=devices.arrival_kwh[g, rows],
        goal_kwh=devices.target_kwh[g, rows],
        final_goal_kwh=np.zeros(plugged.shape[1:]),
    )


def _held(plant: Plant, w: Window, plan: Solution) -> Floats:
    """Energy of every device at the end of each row [H, B, D], before the next one comes."""
    flowed = plant.step_hours * (plant.device_efficiency * plan.x.taken - plan.x.given / plant.device_efficiency)
    held, stored = np.zeros_like(flowed), w.device_kwh
    for k in range(w.buy.size):
        stored = (np.where(np.isnan(w.arrival_kwh[k]), stored, w.arrival_kwh[k]) + flowed[k]) * w.plugged[k]
        held[k] = stored
    return held


def _money(plant: Plant, w: Window, plan: Solution) -> float:
    """What the bill would say of the plan if the equipment were as simple as the problem says."""
    x, hours = plan.x, plant.step_hours
    energy = w.buy[:, None] * (x.bought + x.over) - w.sell[:, None] * x.sold
    wear = w.wear_price * (x.charge + x.discharge + x.given.sum(-1))
    spent = w.battery_kwh - x.stored[-1]
    return float(hours * (energy + wear).sum() + w.peak_price * x.peak.sum() + w.final_price * spent.sum())


COMPONENT = Component("window-lp", WindowLpSettings, WindowLp)
_contract: type[Oracle] = WindowLp
