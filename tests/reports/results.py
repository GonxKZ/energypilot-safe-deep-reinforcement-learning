"""Results in a folder, as a run leaves them there."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from energypilot.statistics.summary import indicators, summary
from tests.statistics.tables import table

MAIN = """\
method,cost,gain,low,high,complies,verdict,self_consumption,batches
mpc,46.128,3.75,1.5,6.0049,true,wins,0.81249,1.50
self-consumption,49.9,0.0,0.0,0.0,true,reference,0.7,2.25
"idle | nobody",69.724,-19.82,-22.5,-17.1,false,loses,NaN,-3
"""


def write_results(folder: Path, name: str = "main", text: str = MAIN, clean: bool | None = True) -> Path:
    """``results/study/<name>.csv`` and what tells where it comes from. It gives back the path of the table."""
    study = folder / "results" / "study"
    study.mkdir(parents=True, exist_ok=True)
    (study / f"{name}.csv").write_text(text)
    (study / "manifest.json").write_text(json.dumps({"commit": "0123abc", "clean": clean}))
    return study / f"{name}.csv"


REFERENCE, PLAN = "tuned rule", "best plan"
PIECES = {"scenario": "synthetic", "forecaster": "persistence", "safety": "boxes"}


def scores(seeds: int = 10) -> pl.DataFrame:
    """A rule, an agent with several networks, one that misses service and the best plan, in eight weeks."""
    rng = np.random.default_rng(3)
    weeks = 50 + 4 * rng.normal(size=8)
    costs = {
        REFERENCE: [weeks.tolist()],
        "agent": [(weeks - 6 + rng.normal(size=8) + of_seed).tolist() for of_seed in rng.normal(size=seeds)],
        "greedy": [(weeks - 9).tolist()],
        PLAN: [(weeks - 12).tolist()],
    }
    shapes = {method: np.shape(values) for method, values in costs.items()}
    peaks = {method: np.full(shape, 20.0 - i) for i, (method, shape) in enumerate(shapes.items())}
    missed = {method: np.full(shape, 1.5 if method == "greedy" else 0.0) for method, shape in shapes.items()}
    nothing = {method: np.zeros(shape) for method, shape in shapes.items()}
    of_metric: dict[str, Any] = {
        "cost": costs,
        "community_peak_kw": peaks,
        "service_kwh": missed,
        "excess_kwh": nothing,
        "request_kwh": nothing,
        "self_consumption": {method: np.full(shape, np.nan) for method, shape in shapes.items()},
    }
    return pl.concat([table(values, metric=metric) for metric, values in of_metric.items()])


def week(methods: Sequence[str]) -> pl.DataFrame:
    """The rows of a week in which every method does something different with the same home."""
    hour = np.arange(168)
    sun = np.clip(np.sin((hour % 24 - 6) / 12 * np.pi), 0, None) * 3
    rows: list[pl.DataFrame] = []
    for i, method in enumerate(methods):
        car = np.where(hour % 24 == 18 + i % 4, 7.4 - i, 0.0)
        net = 1 + car - sun
        columns = {
            "hour": hour.astype(float),
            "day_of_week": hour // 24,
            "hour_of_day": (hour % 24).astype(float),
            "load_kw": np.ones(168),
            "pv_kw": sun,
            "battery_kw": np.zeros(168),
            "car_kw": car,
            "net_kw": net,
            "battery_kwh": 5 + 4 * np.sin(hour / 12 * np.pi + i),
            "buy": np.where(hour % 24 < 8, 0.1, 0.3),
            "sell": np.full(168, 0.05),
            "peak_kw": np.maximum.accumulate(np.clip(net, 0, None)),
            "home_import_kw": np.full(168, 9.0),
            "community_kw": 4 * net,
            "community_import_kw": np.full(168, 30.0),
        }
        rows.append(pl.DataFrame({"method": [method] * 168, "scenario": "s0", "home": "house 1"} | columns))
    return pl.concat(rows)


def write_run(
    folder: Path,
    *,
    title: str | None = "Usual weather",
    clean: bool | None = True,
    rows: pl.DataFrame | None = None,
    bounds: Sequence[str] = (PLAN,),
) -> Path:
    """The folder that ``evaluate`` leaves when its configuration has a comparison."""
    told = scores() if rows is None else rows
    folder.mkdir(parents=True, exist_ok=True)
    summary(told, reference=REFERENCE, service_kwh=0.5, plan=PLAN, bounds=bounds).write_csv(folder / "comparison.csv")
    indicators(told).write_csv(folder / "indicators.csv")
    week(told["method"].unique(maintain_order=True).to_list()).write_csv(folder / "week.csv")
    asked = {"reference": REFERENCE, "plan": PLAN, "unit": "block", "budgets": {"service_kwh": 0.5, "request_kwh": 1.0}}
    pieces: dict[str, Any] = {part: {"name": name, "settings": {}} for part, name in PIECES.items()}
    config: dict[str, Any] = {"title": title, "compare": asked} | pieces
    manifest: dict[str, Any] = {
        "command": "energypilot evaluate --config study.yaml",
        "started": "2026-12-30T12:00:00+01:00",
        "commit": "0123456789abcdef",
        "clean": clean,
        "seeds": [0, 1, 2],
        "banks": [{"name": "synthetic", "split": "synthetic", "fingerprint": "f" * 64}],
        "processor": "Some processor",
        "cores": 8,
        "duration_s": 75.2,
        "memory_mb": 512,
    }
    status: dict[str, Any] = {"status": "finished"}
    for name, value in {"config": config, "manifest": manifest, "status": status}.items():
        (folder / f"{name}.json").write_text(json.dumps(value))
    return folder
