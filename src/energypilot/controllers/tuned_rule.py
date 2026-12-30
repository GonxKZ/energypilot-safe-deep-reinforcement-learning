"""What a good installer would program: keep the energy for the dear hours, charge the car in the cheap ones, avoid peaks."""

from typing import Annotated, Literal

import numpy as np
from pydantic import Field, PositiveFloat

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.contracts.control import Controller, Order, View
from energypilot.controllers.idle import MILLIWATT
from energypilot.registry import Component, Settings

HOURS_AHEAD = 24  # prices are public for about a day
DEARER = 0.25  # part of the price of now that makes an hour worth waiting for
AS_CHEAP = 0.02  # part of a price that is not worth telling apart


class TunedRuleSettings(Settings):
    keep: bool = True  # do not discharge while a dearer hour is coming
    fill: Annotated[float, Field(ge=0, le=1)] = 0.0  # part of the battery that it fills from the grid in the cheapest hours
    peak_kw: PositiveFloat | None = 4.5  # what a home should not go over; null for no target
    charge: Literal["even", "flat-out"] = "even"  # in the cheapest hours of the stay
    feed_devices: bool = True  # whether the battery also feeds cars and appliances


class TunedRule:
    name = "tuned-rule"
    causal = True

    def __init__(self, settings: TunedRuleSettings) -> None:
        self._settings = settings

    def reset(self, copies: Ints, seed: int) -> None:
        pass

    def act(self, view: View) -> Order:
        chosen, battery = self._settings, view.batteries
        ahead = view.outlook(round(HOURS_AHEAD / view.step_hours))
        demand = ahead.load_kw[..., 0] - ahead.pv_kw[..., 0]  # expected in this row, because nobody has measured it yet
        device = self._devices(view, ahead.buy, demand)

        now, low = view.buy[:, None], -battery.power_kw
        waits = ahead.buy.max(-1, keepdims=True) >= now + DEARER * np.abs(now)
        if not chosen.feed_devices:
            low = np.maximum(low, -np.maximum(demand, 0.0))
        if chosen.keep:
            low = np.where(waits, 0.0, low)
        cheapest = _as_cheap(now, ahead.buy.min(-1, keepdims=True))
        lacking = (chosen.fill * battery.full_kwh - battery.stored_kwh) / (np.sqrt(battery.efficiency) * view.step_hours)
        low = np.where(waits & cheapest & (lacking > 0), np.minimum(lacking, battery.power_kw), low)
        if chosen.peak_kw is not None:
            spare = chosen.peak_kw - demand - device.sum(-1)
            low = np.minimum(low, np.maximum(spare, -battery.power_kw))
        return Order(
            battery_low_kw=low,
            battery_high_kw=battery.power_kw,
            device_kw=device,
            trusted=np.ones(view.row.shape, np.bool_),
        )

    def _devices(self, view: View, buy: Floats, demand: Floats) -> Floats:
        """Power [N, B, D] in the cheapest hours of each stay that are enough, with the sun that is left over in any other."""
        devices = view.devices
        lacking = np.maximum(devices.target_kwh - devices.stored_kwh, 0.0) / (devices.efficiency * view.step_hours)
        stays = _first(np.maximum(devices.rows_left, 1), buy.shape[-1])
        prices = np.where(stays, buy[:, None, None], np.inf)
        enough = np.clip(np.ceil(lacking / devices.import_kw), 1, stays.sum(-1)).astype(np.int64)
        dearest = np.take_along_axis(np.sort(prices, -1), enough[..., None] - 1, -1)
        cheap = stays & _as_cheap(prices, dearest)
        share = lacking / cheap.sum(-1) if self._settings.charge == "even" else lacking
        power = np.where(cheap[..., 0], np.clip(share, devices.least_kw, devices.import_kw), 0.0)

        must = np.clip(lacking - (np.maximum(devices.rows_left, 1) - 1) * devices.import_kw, 0.0, devices.import_kw)
        wanted = devices.plugged & (lacking > MILLIWATT)
        power = np.where(wanted, np.maximum(power, must), 0.0)
        sun = np.maximum(-demand, 0.0)
        for d in range(power.shape[-1]):
            taken = np.where(wanted[..., d], np.minimum(np.minimum(sun, lacking[..., d]), devices.import_kw[..., d]), 0.0)
            power[..., d] = np.maximum(power[..., d], np.where(taken >= devices.least_kw[..., d], taken, 0.0))
            sun = np.maximum(sun - power[..., d], 0.0)
        if self._settings.peak_kw is not None:
            waiting = np.where(wanted, power - np.minimum(must, power), 0.0)
            over = np.maximum(power.sum(-1) - np.maximum(self._settings.peak_kw - demand, 0.0), 0.0)
            most = waiting.sum(-1)
            part = np.divide(np.minimum(over, most), most, out=np.zeros_like(most), where=most > 0)
            power = power - waiting * part[..., None]
        starts = power >= devices.least_kw
        return np.where(starts, power, np.where(must > 0, devices.least_kw, 0.0) * wanted)


def _first(many: Ints, rows: int) -> Bools:
    """The first ``many`` of the next rows, in a new last axis."""
    return np.asarray(np.arange(rows) < many[..., None], np.bool_)


def _as_cheap(price: Floats, reference: Floats) -> Bools:
    return np.asarray(price <= reference + AS_CHEAP * np.abs(reference), np.bool_)


COMPONENT = Component("tuned-rule", TunedRuleSettings, TunedRule)
_contract: type[Controller] = TunedRule
