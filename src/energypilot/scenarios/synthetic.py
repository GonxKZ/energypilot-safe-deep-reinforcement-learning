"""An invented community, the same on every machine, for the demo and the tests. No number comes from a real home.

Every scenario has one day of history, the days that are decided and one more day, whose prices are already public.
"""

import hashlib
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import NonNegativeFloat, NonNegativeInt, PositiveInt, model_validator

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import BatteryFleet, DeviceSessions, ScenarioBank, Series
from energypilot.registry import Component, Settings

DAYS_OF_A_MONTH = 30.4
MOST_ROWS = 2_000_000  # of all the homes together; `evaluate` needs up to 1.7 GB to play them

# The two devices of every home: a car and an appliance.
CAPACITY_KWH = np.array([40.0, 1.2])
IMPORT_KW = np.array([7.4, 1.2])
LEAST_KW = np.array([1.4, 0.0])
EFFICIENCY = np.array([0.95, 1.0])
CAR, APPLIANCE = 0, 1


class SyntheticSettings(Settings):
    scenarios: PositiveInt = 2
    homes: PositiveInt = 4
    days: PositiveInt = 3
    step_minutes: Literal[15, 30, 60] = 60
    seed: NonNegativeInt = 0
    home_import_kw: NonNegativeFloat | None = 5.75  # null for no limit
    community_import_kw: NonNegativeFloat | None = 14.0
    peak_price: NonNegativeFloat = 4.81  # a month, for each kW
    peak_floor_kw: NonNegativeFloat = 2.5
    wear_price: NonNegativeFloat = 0.06  # for each kWh that enters or leaves a battery

    @property
    def rows_a_day(self) -> int:
        return 24 * 60 // self.step_minutes

    @model_validator(mode="after")
    def _fits_in_memory(self) -> Self:
        rows = self.scenarios * self.homes * (self.days + 2) * self.rows_a_day
        if rows > MOST_ROWS:
            raise ValueError(f"it would have {rows:,} rows of homes, and {MOST_ROWS:,} are the most")
        return self


def build(settings: SyntheticSettings) -> ScenarioBank:
    scenarios, homes, day = settings.scenarios, settings.homes, settings.rows_a_day
    # One generator for each scenario, so that asking for more of them does not change the first ones.
    generators = [np.random.default_rng([settings.seed, g]) for g in range(scenarios)]
    series = _stack([_draw_series(settings, rng) for rng in generators])
    sessions = _stack([_draw_sessions(settings, rng) for rng in generators])
    every_home, every_device = np.ones((scenarios, homes)), np.ones((scenarios, homes, 1))
    return ScenarioBank(
        name="synthetic",
        split="synthetic",
        step_hours=settings.step_minutes / 60,
        ids=tuple(f"synthetic-{g}" for g in range(scenarios)),
        groups=("nominal",) * scenarios,
        homes=tuple(tuple(f"home-{g}-{b}" for b in range(homes)) for g in range(scenarios)),
        blocks=tuple(f"draw-{g}" for g in range(scenarios)),
        first_row=np.full(scenarios, day),
        last_row=np.full(scenarios, day * (settings.days + 1)),
        peak_price=np.full(scenarios, settings.peak_price),
        peak_floor_kw=np.full(scenarios, settings.peak_floor_kw),
        peak_share=np.full(scenarios, min(settings.days / DAYS_OF_A_MONTH, 1.0)),
        series=Series(**series),
        batteries=BatteryFleet(
            capacity_kwh=6.4 * every_home,
            power_kw=5.0 * every_home,
            efficiency_scale=every_home,
            start_kwh=0.64 * every_home,
            usable_fraction=0.9,
            self_discharge_per_hour=0.0005,
            capacity_loss=8e-5,
            wear_price=settings.wear_price * every_home,
            efficiency_curve=np.array([[0.0, 0.3, 0.7, 0.8, 1.0], [0.83, 0.87, 0.9, 0.9, 0.85]]),
            charge_curve=np.array([[0.0, 0.8, 1.0], [1.0, 1.0, 0.2]]),
            discharge_curve=np.array([[0.0, 1.0], [1.0, 1.0]]),
        ),
        devices=DeviceSessions(
            kind=("car", "appliance"),
            capacity_kwh=every_device * CAPACITY_KWH,
            import_kw=every_device * IMPORT_KW,
            export_kw=every_device * [0.0, 0.0],
            least_kw=every_device * LEAST_KW,
            efficiency=every_device * EFFICIENCY,
            **sessions,
        ),
        faults=None,
        fingerprint=_fingerprint(settings, series | sessions),
    )


def _draw_series(settings: SyntheticSettings, rng: np.random.Generator) -> dict[str, NDArray[Any]]:
    """Clock, demand, sun, weather, prices and limits of one scenario: [T] or [T, B]."""
    days, homes, step = settings.days + 2, settings.homes, settings.step_minutes / 60
    row = np.arange(days * settings.rows_a_day)
    day, row_of_day = row // settings.rows_a_day, row % settings.rows_a_day
    hour = row_of_day * np.float64(step)
    middle = hour + step / 2  # powers are means over the row

    # First what does not depend on the step, so that the same community can be seen by hours or by quarters.
    size = rng.uniform(0.6, 1.4, homes)
    roof_kw = rng.uniform(1.5, 3.5, homes)
    clouds, guess = rng.uniform(0.35, 1.0, days), rng.lognormal(0.0, 0.2, days)
    price_of_day, co2_of_day = rng.uniform(0.8, 1.2, days), rng.uniform(0.8, 1.2, days)
    warmth = rng.normal(0.0, 3.0, days)
    noise = rng.gamma(2.0, 0.08, (row.size, homes))
    passing_clouds = rng.uniform(0.7, 1.0, row.size)

    meals = 0.6 * _bump(middle, 8.0, 1.5) + 1.6 * _bump(middle, 19.5, 2.5)
    clear_sky = np.maximum(np.sin(np.pi * (middle - 6) / 12), 0.0)
    sun = clear_sky * clouds[day]
    dear = (hour >= 16) & (hour < 21)
    # Like a day-ahead market: at 13:00 the prices of the whole next day come out.
    announced = settings.rows_a_day - row_of_day + np.where(hour >= 13, settings.rows_a_day, 0)
    periods = settings.rows_a_day * np.array([1, settings.days + 1, days])  # history, scenario and the day after

    def constant(value: float | None, *shape: int) -> Floats:
        return np.full((row.size, *shape), np.inf if value is None else value)

    return {
        "hour_of_day": hour,
        "day_of_week": day % 7,
        "day_of_year": day % 365 + 1,
        "load_kw": 0.25 + meals[:, None] * size + noise,
        "pv_kw": (sun * passing_clouds)[:, None] * roof_kw,
        "outdoor_c": 15.0 + 6.0 * np.sin(2 * np.pi * (middle - 9) / 24) + warmth[day],
        "buy": np.where(dear, 0.50, 0.21) * price_of_day[day],
        "sell": 0.05 * price_of_day[day],
        "announced_rows": np.minimum(announced, row.size - row),
        "co2_kg": (0.25 - 0.12 * clear_sky) * co2_of_day[day],
        "home_import_kw": constant(settings.home_import_kw, homes),
        "home_export_kw": constant(None, homes),
        "community_import_kw": constant(settings.community_import_kw),
        "community_export_kw": constant(None),
        "period_rows_left": periods[np.searchsorted(periods, row, side="right")] - row,
        "grid_up": np.ones((row.size, homes), np.bool_),
        "pv_issued_kw": (0.85 * sun * guess[day])[:, None] * roof_kw,
    }


def _draw_sessions(settings: SyntheticSettings, rng: np.random.Generator) -> dict[str, NDArray[Any]]:
    """Stays of the devices of one scenario, [T, B, D]. A car sleeps at home, and an appliance runs once a day.

    No session crosses the end of the scenario, so that every control answers for all of them. That is why no car comes on
    the last day.
    """
    an_hour = 60 // settings.step_minutes
    shape = ((settings.days + 2) * settings.rows_a_day, settings.homes, 2)
    plugged, departs = np.zeros(shape, np.bool_), np.zeros(shape, np.bool_)
    arrival, target, reachable = np.full(shape, np.nan), np.zeros(shape), np.zeros(shape)
    declared = np.zeros(shape, np.int64)

    def stay(home: int, device: int, hour: int, hours: int, brought: float, asked: float) -> None:
        first, rows = hour * an_hour, hours * an_hour
        here = (slice(first, first + rows), home, device)
        plugged[here] = True
        arrival[first, home, device] = brought
        target[here] = asked
        reachable[here] = min(brought + hours * IMPORT_KW[device] * EFFICIENCY[device], CAPACITY_KWH[device])
        declared[here] = np.arange(rows, 0, -1)
        departs[first + rows - 1, home, device] = True

    for home in range(settings.homes):
        for day in range(1, settings.days + 1):
            if day < settings.days:
                comes, hours, lacks = rng.integers(16, 21), rng.integers(8, 13), rng.uniform(4.0, 14.0)
                stay(home, CAR, 24 * day + int(comes), int(hours), brought=32.0 - lacks, asked=32.0)
            starts, hours, needs = rng.integers(9, 14), rng.integers(6, 11), rng.uniform(0.6, 1.2)
            stay(home, APPLIANCE, 24 * day + int(starts), int(hours), brought=0.0, asked=needs)

    return {
        "plugged": plugged,
        "arrival_kwh": arrival,
        "target_kwh": target,
        "reachable_kwh": reachable,
        "declared_rows": declared,
        "departs": departs,
    }


def _bump(hour: Floats, center: float, width: float) -> Floats:
    return np.exp(-(((hour - center) / width) ** 2))


def _stack(scenarios: list[dict[str, NDArray[Any]]]) -> dict[str, NDArray[Any]]:
    return {name: np.stack([one[name] for one in scenarios]) for name in scenarios[0]}


def _fingerprint(settings: SyntheticSettings, drawn: dict[str, NDArray[Any]]) -> str:
    """SHA-256 of the settings and of every number, rounded because the last digit of a sine depends on the processor."""
    digest = hashlib.sha256(settings.model_dump_json().encode())
    for values in drawn.values():
        digest.update(np.round(values.astype(np.float64), 6).tobytes())
    return digest.hexdigest()


COMPONENT = Component("synthetic", SyntheticSettings, build)
