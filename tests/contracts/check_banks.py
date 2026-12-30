"""What the simulator, the forecasts and the metrics take for granted in any bank."""

from typing import Any

import numpy as np

from energypilot.contracts.scenario import ScenarioBank

SERIES = {
    "hour_of_day": "GT", "day_of_week": "GT", "day_of_year": "GT", "load_kw": "GTB", "pv_kw": "GTB", "outdoor_c": "GT",
    "buy": "GT", "sell": "GT", "announced_rows": "GT", "co2_kg": "GT", "home_import_kw": "GTB", "home_export_kw": "GTB",
    "community_import_kw": "GT", "community_export_kw": "GT", "period_rows_left": "GT", "grid_up": "GTB", "pv_issued_kw": "GTB",
}  # fmt: skip
BATTERIES = {
    "capacity_kwh": "GB", "power_kw": "GB", "efficiency_scale": "GB", "start_kwh": "GB", "wear_price": "GB",
}  # fmt: skip
DEVICES = {
    "capacity_kwh": "GBD", "import_kw": "GBD", "export_kw": "GBD", "least_kw": "GBD", "efficiency": "GBD", "plugged": "GTBD",
    "arrival_kwh": "GTBD", "target_kwh": "GTBD", "reachable_kwh": "GTBD", "declared_rows": "GTBD", "departs": "GTBD",
}  # fmt: skip
WHOLE = {"day_of_week", "day_of_year", "announced_rows", "period_rows_left", "declared_rows"}
YES_OR_NO = {"grid_up", "plugged", "departs"}


def check_arrays(record: Any, axes: dict[str, str], sizes: dict[str, int]) -> None:
    """Every array has the axes and the type of its contract."""
    for name, letters in axes.items():
        array = getattr(record, name)
        assert array.shape == tuple(sizes[letter] for letter in letters), f"{name} has the shape {array.shape}, not [{letters}]"
        expected = np.int64 if name in WHOLE else np.bool_ if name in YES_OR_NO else np.float64
        assert array.dtype == expected, f"{name} is {array.dtype}, not {expected}"


def check_bank(bank: ScenarioBank) -> None:
    x, z, v = bank.series, bank.batteries, bank.devices
    sizes = {"G": len(bank.ids), "T": x.buy.shape[1], "B": z.capacity_kwh.shape[1], "D": len(v.kind)}
    check_arrays(x, SERIES, sizes)
    check_arrays(z, BATTERIES, sizes)
    check_arrays(v, DEVICES, sizes)
    _check_labels(bank, sizes)
    _check_rows(bank, sizes["T"])
    _check_series(bank)
    _check_prices(bank)
    _check_batteries(bank)
    _check_sessions(bank)


def _check_labels(bank: ScenarioBank, sizes: dict[str, int]) -> None:
    assert len(set(bank.ids)) == sizes["G"], "two scenarios have the same name"
    assert len(bank.groups) == len(bank.homes) == len(bank.blocks) == sizes["G"]
    assert all(len(set(homes)) == sizes["B"] for homes in bank.homes), "a home is twice in its community"
    assert bank.split in {"synthetic", "train", "validation", "test"}
    assert len(bank.fingerprint) == 64, "the fingerprint is not a SHA-256"
    assert set(bank.fingerprint) <= set("0123456789abcdef"), "the fingerprint is not a SHA-256"


def _check_rows(bank: ScenarioBank, rows: int) -> None:
    day = round(24 / bank.step_hours)
    x = bank.series
    assert bank.first_row.shape == bank.last_row.shape == (len(bank.ids),)
    assert (bank.first_row >= day).all(), "a forecast needs 24 hours of history before the first decision"
    assert (bank.first_row < bank.last_row).all()
    assert (bank.last_row + day <= rows).all(), "a plan needs 24 hours of prices after the last decision"
    assert ((x.hour_of_day >= 0) & (x.hour_of_day < 24)).all()
    assert np.allclose(np.diff(x.hour_of_day, axis=1) % 24, bank.step_hours % 24), "the hours do not follow one another"
    assert ((x.day_of_week >= 0) & (x.day_of_week <= 6)).all()
    assert ((x.day_of_year >= 1) & (x.day_of_year <= 366)).all()
    assert (x.announced_rows >= 1).all(), "the price of the present row is always known"
    assert (x.period_rows_left >= 1).all()
    follows = x.period_rows_left[:, 1:] == x.period_rows_left[:, :-1] - 1
    assert (follows | (x.period_rows_left[:, :-1] == 1)).all(), "the rows left of a billing period do not count down to 1"


def _check_series(bank: ScenarioBank) -> None:
    x = bank.series
    limits = ("home_import_kw", "home_export_kw", "community_import_kw", "community_export_kw")
    for name in ("load_kw", "pv_kw", "co2_kg", "pv_issued_kw"):
        assert np.isfinite(getattr(x, name)).all(), f"{name} has values that are not finite"
    for name in ("load_kw", "pv_kw", "co2_kg", "pv_issued_kw", *limits):
        assert (getattr(x, name) >= 0).all(), f"{name} has negative values or holes"
    assert not np.isinf(x.outdoor_c).any()


def _check_prices(bank: ScenarioBank) -> None:
    x = bank.series
    assert ((bank.peak_share > 0) & (bank.peak_share <= 1)).all(), "a billing period pays between nothing and the whole charge"
    assert (bank.peak_floor_kw >= 0).all()
    if bank.split == "test" and np.isnan(x.buy).all():  # sealed: anybody may look at it, and nobody can add up a cost
        return
    for name in ("buy", "sell"):
        assert np.isfinite(getattr(x, name)).all(), f"{name} has values that are not finite"
    assert (x.sell <= x.buy).all(), "a kWh cannot be sold for more than it costs"
    for name, price in (("peak_price", bank.peak_price), ("wear_price", bank.batteries.wear_price)):
        assert (np.isfinite(price) & (price >= 0)).all(), f"{name} is negative or not finite"


def _check_batteries(bank: ScenarioBank) -> None:
    z = bank.batteries
    assert (z.capacity_kwh >= 0).all()
    assert (z.power_kw >= 0).all()
    assert 0 < z.usable_fraction <= 1
    assert 0 <= z.self_discharge_per_hour < 1
    assert z.capacity_loss >= 0
    for name in ("efficiency_curve", "charge_curve", "discharge_curve"):
        curve = getattr(z, name)
        assert curve.shape[0] == 2, f"{name} is not [2, K]"
        assert (np.diff(curve[0]) > 0).all(), f"the positions of {name} do not grow"
        assert (curve[1] >= 0).all()
    round_trip = z.efficiency_scale.max() * z.efficiency_curve[1]
    assert ((round_trip > 0) & (round_trip <= 1)).all(), "the efficiency has to be between 0 and 1"
    reserve = (1 - z.usable_fraction) * z.capacity_kwh
    assert ((z.start_kwh >= reserve - 1e-9) & (z.start_kwh <= z.capacity_kwh)).all(), "a battery starts out of its range"


def _check_sessions(bank: ScenarioBank) -> None:
    v = bank.devices
    here, leaves = v.plugged, v.departs
    capacity, efficiency = v.capacity_kwh[:, None], v.efficiency
    assert ((efficiency > 0) & (efficiency <= 1)).all()
    assert ((v.least_kw >= 0) & (v.least_kw <= v.import_kw)).all()
    assert (v.export_kw >= 0).all()
    assert not (leaves & ~here).any(), "something leaves without having been there"
    assert not (here[:, :-1] & ~here[:, 1:] & ~leaves[:, :-1]).any(), "a session ends without a departure"
    stays = here[:, 1:] & here[:, :-1] & ~leaves[:, :-1]  # the same session goes on in the next row
    opens = here.copy()
    opens[:, 1:] &= ~stays
    assert np.isfinite(v.arrival_kwh[opens]).all(), "a session does not say with how much energy the device comes"
    assert np.isnan(v.arrival_kwh[~opens]).all(), "an arrival energy is written outside the first row of a session"
    assert ((v.arrival_kwh >= 0) & (v.arrival_kwh <= capacity) | ~opens).all(), "a device comes with more than it can hold"
    assert ((v.target_kwh >= 0) & (v.target_kwh <= capacity)).all(), "a device wants more than it can hold"
    assert not v.target_kwh[~here].any()
    assert (v.declared_rows[here] >= 1).all()
    for name in ("target_kwh", "reachable_kwh"):
        values = getattr(v, name)
        assert (values[:, 1:] == values[:, :-1])[stays].all(), f"{name} changes in the middle of a session"
    countdown = np.maximum(v.declared_rows[:, :-1] - 1, 1)
    assert (v.declared_rows[:, 1:] == countdown)[stays].all(), "the declared stay does not count down"
    assert (v.reachable_kwh <= capacity + 1e-9).all()
    assert (v.reachable_kwh[opens] >= v.arrival_kwh[opens]).all(), "what can be reached is less than what the device brings"
