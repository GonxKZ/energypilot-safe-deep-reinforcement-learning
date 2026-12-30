"""Banks that nobody could tell apart at a given row, and that are not the same from there on."""

from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from energypilot.contracts.arrays import Ints
from energypilot.contracts.scenario import ScenarioBank


def moments(bank: ScenarioBank) -> Ints:
    """One row of every scenario, so that all together they go through the day."""
    scenarios, rows = len(bank.ids), int((bank.last_row - bank.first_row).min())
    g = np.arange(scenarios)
    return bank.first_row + g * rows // scenarios + g % max(rows // scenarios, 1)


def other_future(bank: ScenarioBank, cut: Ints) -> ScenarioBank:
    """The same bank up to what can be known when row ``cut`` [G] starts, and another one afterwards.

    Load, sun, weather, CO2, power cuts and early departures change from that very row; prices, from the first that is
    not public; limits and sessions, from the next one; and the solar forecast, from the hour that nobody has issued yet.
    """
    x, v, day = bank.series, bank.devices, round(24 / bank.step_hours)
    rows: int = x.buy.shape[1]
    ahead: Ints = np.arange(rows) - cut[:, None]
    public: Ints = x.announced_rows[np.arange(cut.size), cut][:, None]

    def changed(values: NDArray[Any], since: int | Ints, value: Any) -> NDArray[Any]:
        later = (ahead >= since).reshape(*ahead.shape, *[1] * (values.ndim - 2))
        return np.where(later, value, values).astype(values.dtype)

    series = replace(
        x,
        load_kw=changed(x.load_kw, 0, 1.7 * x.load_kw + 0.3),
        pv_kw=changed(x.pv_kw, 0, 0.4 * x.pv_kw + 0.2),
        outdoor_c=changed(x.outdoor_c, 0, x.outdoor_c + 7.0),
        co2_kg=changed(x.co2_kg, 0, 2.0 * x.co2_kg + 0.1),
        grid_up=changed(x.grid_up, 0, ~x.grid_up),
        buy=changed(x.buy, public, x.buy + 0.4),
        sell=changed(x.sell, public, x.sell - 0.1),
        home_import_kw=changed(x.home_import_kw, 1, 2.0),
        home_export_kw=changed(x.home_export_kw, 1, 1.0),
        community_import_kw=changed(x.community_import_kw, 1, 5.0),
        community_export_kw=changed(x.community_export_kw, 1, 3.0),
        pv_issued_kw=changed(x.pv_issued_kw, day, 0.4 * x.pv_issued_kw + 0.2),
    )
    # Everything that is plugged in leaves after this row, whatever its user said, and nothing else ever comes.
    leaves = v.plugged & (ahead == 0)[..., None, None]
    devices = replace(
        v,
        plugged=changed(v.plugged, 1, False),
        arrival_kwh=changed(v.arrival_kwh, 1, np.nan),
        target_kwh=changed(v.target_kwh, 1, 0.0),
        declared_rows=changed(v.declared_rows, 1, 0),
        departs=changed(v.departs, 1, False) | leaves,
    )
    return replace(bank, series=series, devices=devices)
