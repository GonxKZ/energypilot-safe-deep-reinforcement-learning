"""What a policy sees of its home: numbers near one, the same to learn and to decide.

Most of them come from outside the control: clock, prices, weather, forecasts, limits and declared stays. ``Features.facts``
takes them from a view, and from nowhere else. The rest is what the actions change: energies, meters and peak.
``Features.join`` puts both together, with the same code for who learns and for who decides.
"""

from collections.abc import Sequence
from typing import Literal, Self

import numpy as np
import torch
from pydantic import model_validator
from torch import Tensor, device

from energypilot.contracts.arrays import Floats, Floats32
from energypilot.contracts.control import View
from energypilot.contracts.simulation import CommunityState
from energypilot.environment.types import CPU, Observer, StateBatch
from energypilot.registry import Settings

# Every number is divided by one of these, whatever the bank. The statistics come afterwards.
POWER_KW, ENERGY_KWH = 5.0, 10.0
PRICE, CO2_KG = 0.25, 0.25  # for each kWh
PEAK_COST = 5.0  # for each kW
WARMTH_C = 10.0
DAY_H, WEEK_H = 24.0, 168.0
# Stretches of the next day, in hours since the row that is decided ends. So they last the same with any step.
STRETCHES = {"hour_1": 0, "hour_2": 1, "hour_3": 2, "hours_4_6": 3, "hours_7_12": 6, "hours_13_24": 12}
FORECAST = ("now", *STRETCHES)
ROOMS = ("home_room", "community_room")  # the only ones that can be infinite, without a limit
LOST = ("home_meter_lost", "community_meter_lost", "outdoor_lost", "co2_lost")  # 1 when the measurement did not arrive
OF_A_DEVICE = ("here", "charge", "lacking", "hours_left", "power_needed")
SMALLEST_DEVIATION = 0.05
TINY = 1e-6


class ObservationSettings(Settings):
    """The usual values give 57 numbers in a home with a car and an appliance. Each setting is a variant to compare."""

    forecast: bool = True  # load and sun of the next day, in seven stretches
    community: bool = True  # what the other homes buy, and the room left in the connection they share
    history: bool = False  # load and sun of the last 24 hours, hour by hour
    normalize: bool = True  # with the mean and the deviation of the training bank


class Features:
    """The numbers of an observation before any statistics. NaN is a measurement that did not arrive."""

    def __init__(self, settings: ObservationSettings, kinds: Sequence[str]) -> None:
        """``kinds`` are the devices of every home, as the bank names them."""
        self.settings = settings
        self._devices = len(kinds)
        community, hours_ago = settings.community, range(24, 0, -1)
        self._from_outside = (
            *("hour_sin", "hour_cos", "year_sin", "year_cos", "weekend"),
            *("price_now", *(f"price_{stretch}" for stretch in STRETCHES), "price_mean", "price_sell"),
            *("co2_last", "co2_ahead", "load_last", "sun_last", "outdoor_last"),
            *(f"{what}_{stretch}" for what in ("load", "sun") for stretch in FORECAST if settings.forecast),
            *(f"{what}_{hours}_hours_ago" for what in ("load", "sun") for hours in hours_ago if settings.history),
            *(room for room in ROOMS if community or room != "community_room"),
            *("period_hours_left", "peak_cost"),
            *(mask for mask in LOST if community or mask != "community_meter_lost"),
        )
        self.names = (
            *self._from_outside,
            *("net_last", *(("community_net_last",) if community else ()), "peak"),
            *("battery_charge", "battery_size", "battery_speed"),
            *(f"{kind}_{what}" for kind in kinds for what in OF_A_DEVICE),
        )

    def facts(self, view: View) -> Floats32:
        """All that comes from outside the control, [N, B, K]: features that are ready and what ``join`` needs for the rest."""
        values, shape = self._outside(view), view.last_load_kw.shape
        ready = [np.broadcast_to(x if x.ndim == 2 else x[:, None], shape) for x in (values[name] for name in self._from_outside)]
        batteries, devices = view.batteries, view.devices
        of_devices = np.stack(
            [
                devices.plugged,
                devices.target_kwh,
                devices.rows_left * view.step_hours,
                devices.capacity_kwh,
                devices.import_kw,
                devices.efficiency,
            ],
            -1,
        )
        raw = [batteries.power_kw, np.broadcast_to(view.peak_floor_kw[:, None], shape)]
        return np.concatenate([np.stack([*ready, *raw], -1), of_devices.reshape(*shape, -1)], -1).astype(np.float32)

    def join(self, facts: Tensor, state: StateBatch) -> Tensor:
        """The features [..., B, F]. Nothing here depends on the numbers, so that it can be part of a captured graph."""
        ready = len(self._from_outside)
        battery_kw, floor_kw = facts[..., ready], facts[..., ready + 1]
        of_devices = facts[..., ready + 2 :].reshape(*facts.shape[:-1], self._devices, 6)
        here, target, hours, capacity, most, efficiency = of_devices.unbind(-1)

        lost = facts[..., self._from_outside.index("home_meter_lost")] > 0  # the state keeps the net that nobody could read
        net = torch.where(lost, torch.nan, state.net_kw) / POWER_KW
        full = state.battery_full_kwh.clamp(min=TINY)
        own = [
            net,
            *([net.mean(-1, keepdim=True).expand_as(net)] if self.settings.community else []),
            torch.maximum(state.peak_kw, floor_kw) / POWER_KW,  # under the floor, buying more costs nothing
            state.battery_kwh / full,
            state.battery_full_kwh / ENERGY_KWH,
            battery_kw / full,
        ]
        held = state.device_kwh
        lacking = (target - held).clamp(min=0.0)
        needed = torch.minimum(lacking / (efficiency * hours).clamp(min=TINY), most)
        devices = torch.stack(
            [here, held / capacity.clamp(min=TINY), lacking / ENERGY_KWH, hours / DAY_H, needed / POWER_KW], -1
        ).flatten(-2)
        return torch.cat([facts[..., :ready], torch.stack(own, -1), devices], -1)

    def there(self, facts: Tensor) -> Tensor:
        """1 for every unit [..., B, 1 + D] that can move something: a battery that exists and a device that is plugged in."""
        first = len(self._from_outside)
        plugged = facts[..., first + 2 :: 6]
        return (torch.cat([facts[..., first, None], plugged], -1) > 0).to(facts.dtype)

    def _outside(self, view: View) -> dict[str, Floats]:
        hour = round(1 / view.step_hours)  # rows
        ahead = view.outlook(1 + 24 * hour)
        next_day = ahead.buy[:, 1:].mean(-1)
        alone = view.last_load_kw - view.last_pv_kw
        lost = np.isnan(alone) | np.isnan(view.last_net_kw)
        time = 2 * np.pi * view.hour_of_day / 24
        season = 2 * np.pi * (view.day_of_year - 1) / 365.25
        values: dict[str, Floats] = {
            "hour_sin": np.sin(time),
            "hour_cos": np.cos(time),
            "year_sin": np.sin(season),
            "year_cos": np.cos(season),
            "weekend": (view.day_of_week >= 5).astype(np.float64),
            "price_now": (view.buy - next_day) / PRICE,
            "price_mean": next_day / PRICE,
            "price_sell": view.sell / PRICE,
            "co2_last": view.last_co2_kg / CO2_KG,
            "co2_ahead": ahead.co2_kg[:, 1:].mean(-1) / CO2_KG,
            "load_last": view.last_load_kw / POWER_KW,
            "sun_last": view.last_pv_kw / POWER_KW,
            "outdoor_last": view.last_outdoor_c / WARMTH_C,
            "home_room": _room(view.home_import_kw, alone) / POWER_KW,
            "community_room": _room(view.community_import_kw, alone.sum(-1)) / alone.shape[1] / POWER_KW,
            "period_hours_left": np.minimum(view.period_rows_left * view.step_hours, WEEK_H) / WEEK_H,
            "peak_cost": view.peak_price * view.peak_share / PEAK_COST,
            "home_meter_lost": lost.astype(np.float64),
            "community_meter_lost": lost.any(-1).astype(np.float64),
            "outdoor_lost": np.isnan(view.last_outdoor_c).astype(np.float64),
            "co2_lost": np.isnan(view.last_co2_kg).astype(np.float64),
        }
        for stretch, price in _stretches(ahead.buy, hour).items():
            values[f"price_{stretch}"] = (price - next_day) / PRICE
        for what, now, power in (("load", ahead.load_kw[..., 0], ahead.load_kw), ("sun", ahead.pv_kw[..., 0], ahead.pv_kw)):
            for stretch, mean in ({"now": now} | _stretches(power, hour)).items():
                values[f"{what}_{stretch}"] = mean / POWER_KW
        if self.settings.history:
            values |= _last_day(view, hour)
        return values


class Scales(Settings):
    """Mean, deviation and usual range of every feature in the bank a policy learned from. They travel with its weights."""

    version: Literal[1] = 1  # of the features: with others, the weights would mean nothing
    bank: str
    split: Literal["train", "synthetic"]  # those of any other one would tell the policy about homes it must not know
    fingerprint: str
    names: tuple[str, ...]
    mean: tuple[float, ...]
    deviation: tuple[float, ...]
    low: tuple[float, ...]  # percentile 0.1
    high: tuple[float, ...]  # percentile 99.9; what a room cannot pass when there is no limit

    @model_validator(mode="after")
    def _one_of_each(self) -> Self:
        if not len(self.names) == len(self.mean) == len(self.deviation) == len(self.low) == len(self.high):
            raise ValueError("every feature needs its mean, its deviation and its range")
        if min(self.deviation) < SMALLEST_DEVIATION:
            raise ValueError(f"a deviation under {SMALLEST_DEVIATION} would turn a tiny change into a huge number")
        return self


class FactTable:
    """The facts of every row of a bank, [G, R, B, K], on the device of the learner."""

    def __init__(self, facts: Tensor, first_row: Tensor) -> None:
        self.facts = facts
        self._first_row = first_row

    def at(self, state: StateBatch) -> Tensor:
        return self.facts[state.scenario, state.row - self._first_row[state.scenario]]


class HomeObserver:
    """With a table it can ``encode``, to learn. Without one it only takes a ``look`` at the view, which is all a control has."""

    def __init__(
        self, features: Features, scales: Scales, units: Sequence[int], *, table: FactTable | None = None, where: device = CPU
    ) -> None:
        """``units`` are those of the form of the action: the unit that each of its numbers moves."""
        if scales.names != features.names:
            unknown = sorted(set(scales.names) ^ set(features.names))
            raise ValueError(f"the scales are of another observation: they differ in {', '.join(unknown) or 'the order'}")
        self.scales, self.where = scales, where
        self._features, self._table = features, table
        self._units = torch.tensor(units, device=where)
        mean, deviation, low, high = (
            torch.tensor(values, dtype=torch.float32, device=where)
            for values in (scales.mean, scales.deviation, scales.low, scales.high)
        )
        is_room = torch.tensor([name in ROOMS for name in features.names], device=where)
        self._most = torch.where(is_room, high, torch.inf)
        self._mean, self._deviation = mean, deviation
        # What moves less than the smallest deviation is not new, or a battery would look like another one after a year.
        self._range = self._scaled(low - SMALLEST_DEVIATION), self._scaled(high + SMALLEST_DEVIATION)

    @property
    def names(self) -> tuple[str, ...]:
        return self._features.names

    def encode(self, state: StateBatch) -> Tensor:
        return self._finished(self._features.join(self._facts(state), state))

    def look(self, view: View) -> Tensor:
        state = CommunityState(
            scenario=view.scenario,
            row=view.row,
            battery_kwh=view.batteries.stored_kwh,
            battery_full_kwh=view.batteries.full_kwh,
            device_kwh=view.devices.stored_kwh,
            net_kw=view.last_net_kw,
            peak_kw=view.peak_kw,
        )
        facts = torch.as_tensor(self._features.facts(view), device=self.where)
        return self._finished(self._features.join(facts, StateBatch.of(state, self.where)))

    def active(self, state: StateBatch) -> Tensor:
        return self._features.there(self._facts(state))[..., self._units]

    def outside(self, obs: Tensor) -> Tensor:
        low, high = self._range
        return ((obs < low) | (obs > high)).float().mean(-1)

    def _facts(self, state: StateBatch) -> Tensor:
        if self._table is None:
            raise ValueError("this observer has no table: without a bank it can only look at a view")
        return self._table.at(state)

    def _finished(self, features: Tensor) -> Tensor:
        """More room than anybody had while learning does not change what to do, and what nobody measured is the mean."""
        features = torch.minimum(features, self._most)
        return self._scaled(torch.where(torch.isnan(features), self._mean, features))

    def _scaled(self, features: Tensor) -> Tensor:
        return (features - self._mean) / self._deviation if self._features.settings.normalize else features


def _stretches(values: Floats, hour: int) -> dict[str, Floats]:
    """Mean of each stretch of the next day. ``values`` [..., 1 + 24 hours] begin with the row that is decided."""
    begins = np.array([1 + hour * hours for hours in STRETCHES.values()])
    ends = np.append(begins[1:], values.shape[-1])
    means = np.add.reduceat(values, begins, axis=-1) / (ends - begins)
    return dict(zip(STRETCHES, np.moveaxis(means, -1, 0), strict=True))


def _room(limit: Floats, alone: Floats) -> Floats:
    """What the units could still take with the demand and the sun of the last row. Without a limit it is infinite."""
    return np.where(np.isinf(limit), np.inf, limit - alone)


def _last_day(view: View, hour: int) -> dict[str, Floats]:
    if view.history is None:
        raise ValueError("this observation needs the last 24 hours of the meters, and the view does not bring them")
    values: dict[str, Floats] = {}
    for what, power in zip(("load", "sun"), view.history(24 * hour), strict=True):
        by_hour = power.reshape(*power.shape[:-1], 24, hour).mean(-1) / POWER_KW
        values |= {f"{what}_{24 - k}_hours_ago": by_hour[..., k] for k in range(24)}
    return values


_contract: type[Observer] = HomeObserver
