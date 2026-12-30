"""The linear problem of the predictive control for the whole window at once, with everything that will happen known."""

import numpy as np
from pydantic import PositiveFloat

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Oracle, Plan, View
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Start
from energypilot.controllers._program import Plant, Program, Solution, Window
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
            plan = program.solve(window)
            if plan is None:
                raise ArithmeticError(f"the solver found no plan for the scenario {name!r}")
            power[g, rows, :, 0], power[g, rows, :, 1:] = plan.battery_kw, plan.device_kw
            stored[g, rows, :, 0], stored[g, rows, :, 1:] = plan.x.stored, _held(plant, window, plan)
            objective[g] = _money(plant, window, plan)
        return Plan(power_kw=power, stored_kwh=stored, objective=objective)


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
    # At its reserve a battery still loses a little. The plan puts it back in the next row, if the battery can charge at all.
    floor = np.where(battery.power_kw[g] > 0, np.minimum(battery.floor_kwh[g], battery.stored_kwh[g]) * kept, 0.0)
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
        battery_floor_kwh=np.broadcast_to(floor, plugged.shape[:2]),
        battery_full_kwh=battery.full_kwh[g],
        device_kwh=view.devices.stored_kwh[g],
        device_least_kw=view.devices.least_kw[g],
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
