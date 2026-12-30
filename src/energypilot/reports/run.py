"""What a page needs of a run of ``evaluate``."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from energypilot.reports import ReportError
from energypilot.reports._files import csv_of, json_of
from energypilot.statistics.compare import SHARE_THAT_MATTERS


@dataclass(frozen=True, slots=True, eq=False)
class Played:
    config: dict[str, Any]
    manifest: dict[str, Any]
    comparison: pl.DataFrame  # a row for each method, in the order of the verdicts
    indicators: pl.DataFrame  # a row for each method, seed and scenario
    week: pl.DataFrame  # a row for each method and hour

    @property
    def title(self) -> str:
        return self.config.get("title") or f"Escenarios {self.config['scenario']['name']}"

    @property
    def reference(self) -> str:
        return self.config["compare"]["reference"]

    @property
    def plan(self) -> str | None:
        return self.config["compare"].get("plan")

    @property
    def service_kwh(self) -> float:
        """What anybody may miss in a week and still comply."""
        return self.config["compare"]["budgets"]["service_kwh"]

    @property
    def best(self) -> dict[str, Any] | None:
        """The first of those that comply and compete with the reference. Who has seen the future does not compete."""
        rivals = self.comparison.filter(pl.col("complies"), ~pl.col("bound"), pl.col("method") != self.reference)
        return next(iter(rivals.to_dicts()), None)

    @property
    def margin(self) -> float:
        """The least saving that matters."""
        return SHARE_THAT_MATTERS * abs(self.comparison.filter(method=self.reference)["cost"].item())


def read_run(folder: Path) -> Played:
    """The folder of a run, or a copy of it in ``results``. It has to have finished and to compare with somebody."""
    status, config, manifest = (
        json_of(folder / name, str(folder / name), lost=f", so {folder} is not a finished run of evaluate")
        for name in ("status.json", "config.json", "manifest.json")
    )
    if status["status"] != "finished":
        raise ReportError(f"{folder / 'status.json'} says that the run is {status['status']}")
    comparison, indicators, week = (
        csv_of(folder / name, str(folder / name), lost=". Write `compare` in the configuration and run evaluate again")
        for name in ("comparison.csv", "indicators.csv", "week.csv")
    )
    return Played(config=config, manifest=manifest, comparison=comparison, indicators=indicators, week=week)
