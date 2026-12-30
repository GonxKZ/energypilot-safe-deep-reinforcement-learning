"""A week of one home, row by row, to see what a control does and not only what it costs."""

import numpy as np
import polars as pl

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import HOURS_OF_A_WEEK


def week_of(trace: StepRecord, bank: ScenarioBank, method: str) -> pl.DataFrame:
    """The first week of the first copy. Limits that do not exist are null."""
    f, g = trace.flows, int(trace.flows.scenario[0, 0])
    rows = np.flatnonzero(f.live[:, 0])[: round(HOURS_OF_A_WEEK / f.step_hours)]
    t, series = f.row[rows, 0], bank.series
    home = _shown(bank, g, t)
    battery, devices = f.unit_kw[rows, 0, home, 0], f.unit_kw[rows, 0, home, 1:]
    of_kind = {kind: [d for d, one in enumerate(bank.devices.kind) if one == kind] for kind in bank.devices.kind}
    columns: dict[str, Floats | Ints] = {
        "hour": np.arange(rows.size) * np.float64(f.step_hours),
        "day_of_week": series.day_of_week[g, t],
        "hour_of_day": series.hour_of_day[g, t],
        "load_kw": f.load_kw[rows, 0, home],
        "pv_kw": f.pv_kw[rows, 0, home],
        "battery_kw": battery,
        **{f"{kind}_kw": devices[:, those].sum(-1) for kind, those in of_kind.items()},
        "net_kw": f.net_kw[rows, 0, home],
        "battery_kwh": f.battery_kwh[rows, 0, home],
        "buy": f.buy[rows, 0],
        "sell": f.sell[rows, 0],
        "peak_kw": np.maximum(f.peak_before_kw, f.net_kw)[rows, 0, home],
        "home_import_kw": f.home_import_kw[rows, 0, home],
        "community_kw": f.net_kw[rows, 0].sum(-1),
        "community_import_kw": f.community_import_kw[rows, 0],
    }
    table = pl.DataFrame(columns).with_columns(
        pl.when(pl.col("home_import_kw", "community_import_kw").is_finite()).then(pl.col("home_import_kw", "community_import_kw"))
    )
    labels = pl.DataFrame({"method": [method] * rows.size, "scenario": bank.ids[g], "home": bank.homes[g][home]})
    return pl.concat([labels, table], how="horizontal")


def _shown(bank: ScenarioBank, g: int, t: Ints) -> int:
    """The first of the homes that have most of these: a battery, sun and somebody who plugs something in."""
    has = [
        bank.batteries.capacity_kwh[g] > 0,
        (bank.series.pv_kw[g, t] > 0).any(0),
        bank.devices.plugged[g, t].any((0, 2)),
    ]
    return int(np.sum(has, axis=0).argmax())
