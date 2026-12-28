"""Small banks written by hand, for the tests that have to know every number."""

from dataclasses import replace
from typing import Any

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import BatteryFleet, DeviceSessions, ScenarioBank, Series

CAR, APPLIANCE = 0, 1


def still_bank(*, scenarios: int = 1, homes: int = 1, rows: int = 24, step_hours: float = 1.0) -> ScenarioBank:
    """Nothing happens here: no demand, no sun, no cars and no limits, and a kWh always costs 0.25.

    A battery holds 10 kWh, moves 5 kW, keeps 1 kWh in reserve, loses a tenth each way and never wears out. A car holds
    40 kWh, takes from 1.4 to 7 kW and loses a fifth. An appliance holds 2 kWh, takes up to 2 kW and loses nothing.
    """
    day = round(24 / step_hours)
    total = rows + 2 * day
    per_row, per_home, per_unit = (scenarios, total), (scenarios, total, homes), (scenarios, total, homes, 2)
    clock: Floats = np.tile(np.arange(total) * np.float64(step_hours), (scenarios, 1))
    devices = np.ones((scenarios, homes, 1))
    return ScenarioBank(
        name="still",
        split="synthetic",
        step_hours=step_hours,
        ids=tuple(f"still-{g}" for g in range(scenarios)),
        groups=("nominal",) * scenarios,
        homes=tuple(tuple(f"home-{b}" for b in range(homes)) for _ in range(scenarios)),
        blocks=("week-0",) * scenarios,
        first_row=np.full(scenarios, day),
        last_row=np.full(scenarios, day + rows),
        peak_price=np.zeros(scenarios),
        peak_floor_kw=np.zeros(scenarios),
        peak_share=np.ones(scenarios),
        series=Series(
            hour_of_day=clock % 24,
            day_of_week=(clock // 24).astype(np.int64) % 7,
            day_of_year=(clock // 24).astype(np.int64) + 1,
            load_kw=np.zeros(per_home),
            pv_kw=np.zeros(per_home),
            outdoor_c=np.full(per_row, 15.0),
            buy=np.full(per_row, 0.25),
            sell=np.zeros(per_row),
            announced_rows=np.tile(total - np.arange(total), (scenarios, 1)),
            co2_kg=np.full(per_row, 0.2),
            home_import_kw=np.full(per_home, np.inf),
            home_export_kw=np.full(per_home, np.inf),
            community_import_kw=np.full(per_row, np.inf),
            community_export_kw=np.full(per_row, np.inf),
            period_rows_left=np.tile(total - np.arange(total), (scenarios, 1)),
            grid_up=np.ones(per_home, np.bool_),
            pv_issued_kw=np.zeros(per_home),
        ),
        batteries=BatteryFleet(
            capacity_kwh=np.full((scenarios, homes), 10.0),
            power_kw=np.full((scenarios, homes), 5.0),
            efficiency_scale=np.ones((scenarios, homes)),
            start_kwh=np.full((scenarios, homes), 5.0),
            usable_fraction=0.9,
            self_discharge_per_hour=0.0,
            capacity_loss=0.0,
            wear_price=np.zeros((scenarios, homes)),
            efficiency_curve=np.array([[0.0, 1.0], [0.81, 0.81]]),
            charge_curve=np.array([[0.0, 1.0], [1.0, 1.0]]),
            discharge_curve=np.array([[0.0, 1.0], [1.0, 1.0]]),
        ),
        devices=DeviceSessions(
            kind=("car", "appliance"),
            capacity_kwh=devices * [40.0, 2.0],
            import_kw=devices * [7.0, 2.0],
            export_kw=devices * [0.0, 0.0],
            least_kw=devices * [1.4, 0.0],
            efficiency=devices * [0.8, 1.0],
            plugged=np.zeros(per_unit, np.bool_),
            arrival_kwh=np.full(per_unit, np.nan),
            target_kwh=np.zeros(per_unit),
            reachable_kwh=np.zeros(per_unit),
            declared_rows=np.zeros(per_unit, np.int64),
            departs=np.zeros(per_unit, np.bool_),
        ),
        faults=None,
        fingerprint="0" * 64,
    )


def with_series(bank: ScenarioBank, **changes: Any) -> ScenarioBank:
    """The same bank with other values in some series. A number or a short array fills the whole series."""
    shapes = {name: np.asarray(getattr(bank.series, name)) for name in changes}
    filled = {
        name: np.broadcast_to(np.asarray(value, shapes[name].dtype), shapes[name].shape).copy() for name, value in changes.items()
    }
    return replace(bank, series=replace(bank.series, **filled))


def with_batteries(bank: ScenarioBank, **changes: Any) -> ScenarioBank:
    return replace(bank, batteries=replace(bank.batteries, **changes))


def with_devices(bank: ScenarioBank, **changes: Any) -> ScenarioBank:
    return replace(bank, devices=replace(bank.devices, **changes))


def with_session(
    bank: ScenarioBank,
    *,
    first: int,
    rows: int,
    arrival: float,
    target: float,
    where: tuple[int, int, int] = (0, 0, CAR),  # scenario, home and device
    declared: int | None = None,
    reachable: float | None = None,
) -> ScenarioBank:
    """The same bank with one more session. ``declared`` is the stay the user announced, if it was not the real one."""
    old, (g, b, d) = bank.devices, where
    copies: dict[str, Any] = {
        name: getattr(old, name).copy()
        for name in ("plugged", "arrival_kwh", "target_kwh", "reachable_kwh", "declared_rows", "departs")
    }
    stay = slice(first, first + rows)
    copies["plugged"][g, stay, b, d] = True
    copies["arrival_kwh"][g, first, b, d] = arrival
    copies["target_kwh"][g, stay, b, d] = target
    copies["declared_rows"][g, stay, b, d] = np.maximum((declared or rows) - np.arange(rows), 1)
    copies["departs"][g, first + rows - 1, b, d] = True
    flat_out: Floats = arrival + rows * bank.step_hours * old.import_kw * old.efficiency
    copies["reachable_kwh"][g, stay, b, d] = min(flat_out[g, b, d], old.capacity_kwh[g, b, d]) if reachable is None else reachable
    return with_devices(bank, **copies)
