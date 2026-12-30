"""Four measured Californian homes at a time. Each has sun on its roof, a battery, a real car and an appliance that can wait.

A scenario joins four homes, a block of consecutive days and the draws of a seed: tariff, limits, cars, appliances and how
wrong the solar forecast is. Around the days that are decided there are 24 free hours, which belong to no split.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from typing import Any, Self

import numpy as np
import polars as pl
from pydantic import Field, NonNegativeFloat, PositiveFloat, model_validator

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.contracts.scenario import DeviceSessions, ScenarioBank, Series
from energypilot.registry import Component, Settings
from energypilot.scenarios._appliances import appliances
from energypilot.scenarios._batteries import home_batteries
from energypilot.scenarios._draws import between, one_of, some_of, two_period_prices
from energypilot.scenarios._fingerprint import fingerprinted
from energypilot.scenarios._gate import sealed
from energypilot.scenarios._sessions import cars
from energypilot.scenarios._splits import Part, appliance_members, blocks_2022, car_users, cycles_year, homes_2022
from energypilot.scenarios._stays import Calendar, Device, laid
from energypilot.scenarios._sun import issued_factor
from energypilot.sources import citylearn_2022

HOMES, DAY = 4, 24
DAYS_OF_A_MONTH = 30.4
CALENDAR = Calendar(day_of_year=213, day_of_week=0, first_row=1, rows=8760)  # its row 1 begins a 1st of August, a Monday
STAGES = ("stage-1", "stage-2", "stage-3")  # only the battery; the car too; everything, with limits and a price for the peak


@dataclass(frozen=True, slots=True, kw_only=True)
class Recipe:
    """What makes a bank, besides its settings."""

    rows: Part  # whose days are decided. It is the split of the bank
    people: Part  # whose homes, cars and appliances
    communities: int  # of all those that four of the homes can make
    draws: int  # for each community and block
    first_seed: int
    group: str = "nominal"


RECIPES = {
    "train": Recipe(rows="train", people="train", communities=15, draws=4, first_seed=0),
    "train-varied": Recipe(rows="train", people="train", communities=15, draws=4, first_seed=1000, group="randomized"),
    "train-stages": Recipe(rows="train", people="train", communities=15, draws=4, first_seed=2000),
    "validation": Recipe(rows="validation", people="validation", communities=1, draws=4, first_seed=10_000),
    "validation-varied": Recipe(
        rows="validation", people="validation", communities=1, draws=4, first_seed=11_000, group="randomized"
    ),
    "e0": Recipe(rows="validation", people="train", communities=4, draws=1, first_seed=12_000),
    "e1": Recipe(rows="test", people="train", communities=4, draws=1, first_seed=50_000),
    "e2": Recipe(rows="test", people="test", communities=1, draws=4, first_seed=51_000),
}


def _usual(in_training: Any, elsewhere: float) -> Any:
    """The value of a limit that nobody writes: what is drawn in training, or the only number of the other banks."""
    return Field(default_factory=lambda known: in_training if known["bank"].startswith("train") else elsewhere)


class CaliforniaSettings(Settings):
    bank: str = "validation"  # one of ``RECIPES``. The two limits depend on it, so they come right after
    # One limit for all, several from which each home draws its own, or null for none.
    home_import_kw: PositiveFloat | tuple[PositiveFloat, ...] | None = _usual((4.6, 5.75, 6.9), 5.75)
    # One limit for all, the ends of an interval from which each community draws its own, or null for none.
    community_import_kw: PositiveFloat | tuple[PositiveFloat, PositiveFloat] | None = _usual((12.0, 18.0), 14.0)
    wear_price: NonNegativeFloat = 0.06  # for each kWh that enters or leaves a battery
    peak_price: NonNegativeFloat = 4.81  # a month, for each kW
    peak_floor_kw: NonNegativeFloat = 2.5
    appliance_scale: PositiveFloat = 1.0  # multiplies the energy and the power of every cycle
    car_export_kw: NonNegativeFloat = 0.0  # what a car can give back, up to the power of its charger

    @model_validator(mode="after")
    def _makes_sense(self) -> Self:
        if self.bank not in RECIPES:
            raise ValueError(f"there is no bank called {self.bank!r}; there are {', '.join(RECIPES)}")
        if self.home_import_kw == ():
            raise ValueError("home_import_kw has no limit from which to draw; write null for none")
        if isinstance(self.community_import_kw, tuple) and self.community_import_kw[0] > self.community_import_kw[1]:
            raise ValueError("the first end of the interval of community_import_kw is above the second")
        return self


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Cases:
    """Which homes, days and seed has each scenario."""

    homes: Ints  # [G, B] numbers of the buildings
    begins: Ints  # [G] first row that is decided, in the year of the data
    decided: Ints  # [G] how many are
    seeds: Sequence[int]  # [G]
    groups: Sequence[str]  # [G]

    @property
    def rows(self) -> Ints:
        """Rows of the year of each scenario, [G, T]: a free day, the days that are decided and another free day.

        If a block is shorter than the rest, its last free day is repeated: what follows it belongs to another split.
        """
        gone = np.arange(DAY + self.decided.max() + DAY)
        beyond = gone - (DAY + self.decided + DAY)[:, None]
        return self.begins[:, None] - DAY + gone - DAY * (np.maximum(beyond, -1) // DAY + 1)

    def names(self, bank: str) -> list[str]:
        """The name of a scenario ends in the five digits of its seed, and in its stage if there are several."""
        stages = [f"-{group}" if group in STAGES else "" for group in self.groups]
        return [f"{bank}-{seed:05d}{stage}" for seed, stage in zip(self.seeds, stages, strict=True)]

    def are(self, *groups: str) -> Bools:
        """Which scenarios are of one of those groups, [G]."""
        return np.array([group in groups for group in self.groups])

    def varying(self, purpose: str, low: float, high: float) -> Floats:
        """What multiplies something of each home, [G, B]. It is 1 unless the conditions of the scenario vary."""
        return np.where(self.are("randomized")[:, None], between(self.seeds, purpose, low, high, HOMES), 1.0)


def _cases(bank: str) -> _Cases:
    recipe = RECIPES[bank]
    blocks = blocks_2022(recipe.rows)
    once = [(homes, block) for homes in _communities(recipe) for block in blocks for _ in range(recipe.draws)]
    groups = STAGES if bank == "train-stages" else (recipe.group,)
    every = once * len(groups)  # the stages are the same scenarios, with the same seeds
    return _Cases(
        homes=np.array([homes for homes, _ in every]),
        begins=np.array([first for _, (first, _) in every]),
        decided=np.array([last - first for _, (first, last) in every]),
        seeds=[recipe.first_seed + i for i in range(len(once))] * len(groups),
        groups=[group for group in groups for _ in once],
    )


def _communities(recipe: Recipe) -> list[tuple[int, ...]]:
    """If only some are wanted, they are the first ones in the order of their SHA-256, so that nobody chooses them."""

    def order(homes: tuple[int, ...]) -> str:
        return sha256(f"energypilot/v1/community/{'+'.join(map(str, homes))}".encode()).hexdigest()

    return sorted(sorted(combinations(homes_2022(recipe.people), HOMES), key=order)[: recipe.communities])


def build(settings: CaliforniaSettings) -> ScenarioBank:
    recipe, cases = RECIPES[settings.bank], _cases(settings.bank)
    month_paid = cases.decided / DAY / DAYS_OF_A_MONTH
    if recipe.rows == "train":  # its blocks last the same, and a control would only learn what the peak is worth in them
        month_paid = between(cases.seeds, "part of the month", 0.15, 1.0)
    bank = ScenarioBank(
        name=f"california-2022-{settings.bank}",
        split=recipe.rows,
        step_hours=1.0,
        ids=tuple(cases.names(settings.bank)),
        groups=tuple(cases.groups),
        homes=tuple(tuple(f"building-{home}" for home in homes) for homes in cases.homes),
        blocks=tuple(f"rows-{first:04d}-{first + rows - 1:04d}" for first, rows in zip(cases.begins, cases.decided, strict=True)),
        first_row=np.full(cases.decided.shape, DAY),
        last_row=DAY + cases.decided,
        peak_price=np.where(cases.are(*STAGES[:2]), 0.0, settings.peak_price),
        peak_floor_kw=np.full(cases.decided.shape, settings.peak_floor_kw),
        peak_share=month_paid,
        series=_series(settings, cases),
        batteries=home_batteries(
            capacity_times=cases.varying("battery capacity", 0.5, 2.0),
            efficiency_times=cases.varying("battery efficiency", 0.9, 1.05),
            wear_price=settings.wear_price,
        ),
        devices=_devices(settings, recipe, cases),
        faults=None,
        fingerprint="",
    )
    return sealed(fingerprinted(bank, settings.model_dump_json()))


def _series(settings: CaliforniaSettings, cases: _Cases) -> Series:
    row = cases.rows
    total: int = row.shape[1]
    day, hour = np.divmod(row - CALENDAR.first_row, DAY)
    hour_of_day, day_of_week = hour.astype(np.float64), (day + CALENDAR.day_of_week) % 7
    gone, last_row = np.arange(total), DAY + cases.decided[:, None]
    period_ends = np.where(gone < DAY, DAY, np.where(gone < last_row, last_row, total))  # what is decided is one period

    at = row % CALENDAR.rows  # the day before the first one is the last one of the year
    load_kw, sun_kw = _read_homes(cases.homes, at)
    sun_kw = sun_kw * cases.varying("sun", 0.5, 1.5)[:, None]
    home_limits, community_limits = _limits(settings, cases)
    return Series(
        hour_of_day=hour_of_day,
        day_of_week=day_of_week,
        day_of_year=(day + CALENDAR.day_of_year - 1) % 365 + 1,
        load_kw=load_kw * cases.varying("demand", 0.7, 1.3)[:, None],
        pv_kw=sun_kw,
        outdoor_c=_read("weather.csv", "outdoor_dry_bulb_temperature")[at, 0],
        buy=two_period_prices(cases.seeds, hour_of_day, day_of_week),
        sell=np.zeros(row.shape),
        announced_rows=np.tile(total - gone, (row.shape[0], 1)),  # a contract, so nobody waits for the prices of tomorrow
        co2_kg=_read("carbon_intensity.csv", "carbon_intensity")[at, 0],
        home_import_kw=np.repeat(home_limits[:, None], total, axis=1),
        home_export_kw=np.full(load_kw.shape, np.inf),
        community_import_kw=np.repeat(community_limits[:, None], total, axis=1),
        community_export_kw=np.full(row.shape, np.inf),
        period_rows_left=period_ends - gone,
        grid_up=np.ones(load_kw.shape, np.bool_),
        pv_issued_kw=sun_kw * issued_factor(cases.seeds, total // DAY)[..., None],
    )


def _limits(settings: CaliforniaSettings, cases: _Cases) -> tuple[Floats, Floats]:
    """What each home, [G, B], and each community, [G], may take from the grid."""
    home, community = settings.home_import_kw, settings.community_import_kw
    homes, communities = np.full(cases.homes.shape, np.inf), np.full(cases.decided.shape, np.inf)
    if home is not None:
        homes = one_of(cases.seeds, "home limits", home if isinstance(home, tuple) else (home,), HOMES)
    if community is not None:
        low, high = community if isinstance(community, tuple) else (community, community)
        communities = between(cases.seeds, "community limit", low, high)
    none = cases.are(*STAGES[:2])
    return np.where(none[:, None], np.inf, homes), np.where(none, np.inf, communities)


def _devices(settings: CaliforniaSettings, recipe: Recipe, cases: _Cases) -> DeviceSessions:
    garage = cars(car_users(recipe.people), CALENDAR, export_kw=settings.car_export_kw)
    laundry = appliances(appliance_members(recipe.people), cycles_year(recipe.people), CALENDAR, scale=settings.appliance_scale)
    car_of = some_of(cases.seeds, "cars", len(garage), HOMES)
    machine_of = some_of(cases.seeds, "appliances", len(laundry), HOMES)
    with_car, with_machine = ~cases.are("stage-1"), ~cases.are("stage-1", "stage-2")

    def chosen(offered: Sequence[Device], which: int, comes: bool) -> Device:
        return offered[which] if comes else offered[which].unplugged()

    devices = [
        [
            (chosen(garage, car, with_car[g]), chosen(laundry, machine, with_machine[g]))
            for car, machine in zip(car_of[g], machine_of[g], strict=True)
        ]
        for g in range(len(cases.seeds))
    ]
    row = cases.rows
    return laid(
        devices,
        kind=("car", "appliance"),
        start=row[:, 0],
        first_row=np.full(cases.decided.shape, DAY),
        last_row=DAY + cases.decided,
        rows=row.shape[1],
        step_hours=1.0,
    )


def _read_homes(homes: Ints, at: Ints) -> tuple[Floats, Floats]:
    """Demand and sun of each home, [G, T, B], in kW."""
    roofs = json.loads(citylearn_2022.SOURCE.read("schema.json"))["buildings"]
    numbers, column = np.unique(homes, return_inverse=True)
    names = [f"Building_{number}" for number in numbers]
    year = np.stack([_read(f"{name}.csv", "non_shiftable_load", "solar_generation") for name in names], axis=-1)
    roof_kw = np.array([roofs[name]["pv"]["attributes"]["nominal_power"] for name in names])
    where = at[:, :, None], column.reshape(homes.shape)[:, None]
    return year[:, 0][where], (year[:, 1] / 1000 * roof_kw)[where]  # the sun comes in W for each kW of the roof


def _read(path: str, *columns: str) -> Floats:
    """Some columns of a file, [8760, columns]. Nobody reads those called *_predicted_*: they are the exact future."""
    table = pl.read_csv(citylearn_2022.SOURCE.read(path), columns=columns)
    return table.select(columns).to_numpy().astype(np.float64)


COMPONENT = Component("california-2022", CaliforniaSettings, build)
