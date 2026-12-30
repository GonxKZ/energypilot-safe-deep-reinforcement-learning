"""What a page needs of a run of ``evaluate``."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from energypilot.reports import ReportError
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
    status = _json(folder / "status.json")["status"]
    if status != "finished":
        raise ReportError(f"{folder / 'status.json'} says that the run is {status}")
    remedy = "Write `compare` in the configuration and run evaluate again"
    return Played(
        config=_json(folder / "config.json"),
        manifest=_json(folder / "manifest.json"),
        comparison=_table(folder / "comparison.csv", remedy),
        indicators=_table(folder / "indicators.csv", remedy),
        week=_table(folder / "week.csv", remedy),
    )


def _json(file: Path) -> dict[str, Any]:
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ReportError(f"{file}: there is no such file, so {file.parent} is not a finished run of evaluate") from None


def _table(file: Path, remedy: str) -> pl.DataFrame:
    if not file.exists():
        raise ReportError(f"{file}: there is no such file. {remedy}")
    return pl.read_csv(file, infer_schema_length=None)
