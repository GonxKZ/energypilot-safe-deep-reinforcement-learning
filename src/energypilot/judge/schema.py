"""One community written the way CityLearn reads it: a few files and the schema that names them.

https://www.citylearn.net/overview/schema.html
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank

# What CityLearn wants to know about the weather and the comfort of a home. No power depends on it here.
WEATHER = ("outdoor_dry_bulb_temperature", "outdoor_relative_humidity", "diffuse_solar_irradiance", "direct_solar_irradiance")
COMFORT = {
    "daylight_savings_status": 0,
    "indoor_dry_bulb_temperature": 20.0,
    "average_unmet_cooling_setpoint_difference": 0.0,
    "indoor_relative_humidity": 50.0,
    "dhw_demand": 0.0,
    "cooling_demand": 0.0,
    "heating_demand": 0.0,
}
FLAT = [[0.0, 1.0], [1.0, 1.0]]
# CityLearn keeps the demand with seven digits. Without this slack it would cut a home that is exactly at its limit.
SLACK_KW = 1e-5
UNLIMITED_KW = 1e6


def write(
    folder: Path, bank: ScenarioBank, g: int, row: int, battery_kwh: Floats, device_kwh: Floats, *, home_limits: bool
) -> dict[str, Any]:
    """Write scenario ``g`` from ``row`` to its end, and return its schema.

    ``battery_kwh`` [B] and ``device_kwh`` [B, D] are what each unit holds when ``row`` starts. With ``home_limits``,
    CityLearn also cuts what a home takes over the limit of its connection.
    """
    rows = slice(row, int(bank.last_row[g]) + 1)  # CityLearn wants one more row than the steps it takes
    count, seconds = rows.stop - rows.start, round(3600 * bank.step_hours)
    _save(folder / "weather.csv", {f"{name}{ahead}": np.zeros(count) for name in WEATHER for ahead in ("", *_AHEAD)})
    buildings: dict[str, Any] = {}
    vehicles: dict[str, Any] = {}
    for b in range(battery_kwh.size):
        _save(folder / f"home_{b}.csv", _home(bank, g, rows, b))
        has_battery = bank.batteries.capacity_kwh[g, b] > 0
        home: dict[str, Any] = {
            "include": True,
            "energy_simulation": f"home_{b}.csv",
            "weather": "weather.csv",
            "inactive_observations": [],
            "inactive_actions": [] if has_battery else ["electrical_storage"],
            "chargers": {},
            # Of the two ways to read the sun, the one that takes it as the energy of each row.
            "pv": {
                "type": "citylearn.energy_model.PV",
                "autosize": False,
                "attributes": {"nominal_power": 1.0, "generation_mode": "absolute"},
            },
        }
        if has_battery:
            home["electrical_storage"] = _battery(bank, g, b, float(battery_kwh[b]))
        if home_limits:
            limit = np.minimum(bank.series.home_import_kw[g, rows, b] + SLACK_KW, UNLIMITED_KW)
            _save(folder / f"limit_{b}.csv", {"kw": limit})
            home["electrical_service"] = {
                "mode": "single_phase",
                "limits": {"total": {"import_kw": UNLIMITED_KW}},
                "available_grid_power": {"filename": f"limit_{b}.csv", "column": "kw"},
            }
        for d in np.flatnonzero(bank.devices.plugged[g, rows, b].any(0)).tolist():
            _save(folder / f"charger_{b}_{d}.csv", _sessions(bank, g, rows, b, d, float(device_kwh[b, d])))
            home["chargers"][f"charger_{b}_{d}"] = _charger(bank, g, b, d)
            vehicles[f"vehicle_{b}_{d}"] = _vehicle(bank, g, b, d)
        buildings[f"home_{b}"] = home
    return {
        "random_seed": 0,
        "root_directory": str(folder),
        "central_agent": False,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": count - 1,
        "episode_time_steps": count,
        "rolling_episode_split": False,
        "random_episode_split": False,
        "seconds_per_time_step": seconds,
        "dataset_seconds_per_time_step": seconds,
        "observations": {},
        "actions": {"electrical_storage": {"active": True}, "electric_vehicle_storage": {"active": True}},
        "reward_function": {"type": "citylearn.reward_function.CostReward", "attributes": {}},
        "electric_vehicles_def": vehicles,
        "buildings": buildings,
    }


_AHEAD = ("_predicted_1", "_predicted_2", "_predicted_3")


def _save(path: Path, columns: Mapping[str, Any]) -> None:
    pl.DataFrame(columns).write_csv(path)


def _home(bank: ScenarioBank, g: int, rows: slice, b: int) -> dict[str, Any]:
    series, clock = bank.series, bank.series.hour_of_day[g, rows]
    return {
        "month": 1,
        "hour": np.floor(clock).astype(np.int64) + 1,  # from 1 to 24
        "minutes": np.round(clock % 1 * 60).astype(np.int64),
        "day_type": series.day_of_week[g, rows] + 1,
        "non_shiftable_load": series.load_kw[g, rows, b] * bank.step_hours,
        "solar_generation": series.pv_kw[g, rows, b] * bank.step_hours,
        **COMFORT,
    }


def _battery(bank: ScenarioBank, g: int, b: int, stored_kwh: float) -> dict[str, Any]:
    fleet = bank.batteries
    capacity = float(fleet.capacity_kwh[g, b])
    # The kernel takes the losses of standing still from every row, and CityLearn from every row but the first.
    kept = (1.0 - fleet.self_discharge_per_hour) ** bank.step_hours
    return {
        "type": "citylearn.energy_model.Battery",
        "autosize": False,
        "attributes": {
            "capacity": capacity,
            "nominal_power": float(fleet.power_kw[g, b]),
            "initial_soc": stored_kwh * kept / capacity,
            "efficiency": 1.0,  # the curve already has all of it
            "depth_of_discharge": fleet.usable_fraction,
            "loss_coefficient": fleet.self_discharge_per_hour,
            "capacity_loss_coefficient": fleet.capacity_loss,
            "power_efficiency_curve": (fleet.efficiency_curve * [[1.0], [fleet.efficiency_scale[g, b]]]).T.tolist(),
            "capacity_power_curve": fleet.charge_curve.T.tolist(),
            "discharge_power_curve": fleet.discharge_curve.T.tolist(),
        },
    }


def _sessions(bank: ScenarioBank, g: int, rows: slice, b: int, d: int, held_kwh: float) -> dict[str, Any]:
    """Every arrival carries the energy of its car. Without it, CityLearn goes on with the one of the visit before."""
    devices, capacity = bank.devices, bank.devices.capacity_kwh[g, b, d]
    here, brought = devices.plugged[g, rows, b, d], devices.arrival_kwh[g, rows, b, d].copy()
    if here[0]:
        brought[0] = held_kwh
    visit = np.cumsum(~np.isnan(brought)).tolist()

    def while_here(values: Floats) -> Floats:
        return np.where(here, values, np.nan)

    return {
        "electric_vehicle_charger_state": np.where(here, 1, 3),  # plugged in or away
        "electric_vehicle_id": [f"vehicle_{b}_{d}" if stays else None for stays in here],
        "electric_vehicle_session_id": [f"visit_{k}" if stays else None for k, stays in zip(visit, here, strict=True)],
        "electric_vehicle_departure_time": while_here(devices.declared_rows[g, rows, b, d].astype(np.float64)),
        "electric_vehicle_required_soc_departure": while_here(devices.target_kwh[g, rows, b, d] / capacity),
        "electric_vehicle_estimated_arrival_time": np.nan,
        "electric_vehicle_estimated_soc_arrival": np.nan,
        "electric_vehicle_current_soc": brought / capacity,
    }


def _charger(bank: ScenarioBank, g: int, b: int, d: int) -> dict[str, Any]:
    devices = bank.devices
    return {
        "type": "citylearn.electric_vehicle_charger.Charger",
        "charger_simulation": f"charger_{b}_{d}.csv",
        "autosize": False,
        "soc_unit": "fraction",
        "noise_std": 0.0,
        "attributes": {
            "charger_type": 0,
            "nominal_power": float(devices.import_kw[g, b, d]),
            "efficiency": float(devices.efficiency[g, b, d]),
            "max_charging_power": float(devices.import_kw[g, b, d]),
            "min_charging_power": float(devices.least_kw[g, b, d]),
            "max_discharging_power": float(devices.export_kw[g, b, d]),
            "min_discharging_power": 0.0,
        },
    }


def _vehicle(bank: ScenarioBank, g: int, b: int, d: int) -> dict[str, Any]:
    """A battery without losses of its own, which never asks its charger to slow down."""
    devices = bank.devices
    return {
        "include": True,
        "battery": {
            "type": "citylearn.energy_model.Battery",
            "autosize": False,
            "attributes": {
                "capacity": float(devices.capacity_kwh[g, b, d]),
                "nominal_power": float(devices.import_kw[g, b, d] + devices.export_kw[g, b, d] / devices.efficiency[g, b, d]),
                "initial_soc": 0.0,
                "depth_of_discharge": 1.0,
                "loss_coefficient": 0.0,
                "capacity_loss_coefficient": 0.0,
                "power_efficiency_curve": FLAT,
                "capacity_power_curve": FLAT,
                "discharge_power_curve": FLAT,
            },
        },
    }
