"""From the trace of some copies to one row for each copy and indicator."""

from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np
import polars as pl

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.outcomes import Metric
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.registry import discover

METRICS = "energypilot.metrics"
TIMES = ("decision_ms", "decision_ms_p95")  # they need a trace of their own: ``evaluation.latency``


def score(trace: StepRecord, bank: ScenarioBank, *, method: str, seeds: Ints) -> pl.DataFrame:
    """Every indicator of a trace. ``seeds`` is the label of each copy, [N].

    Each copy is measured alone and only while it lasts. The last digit of a sum depends on the shape of what is added, so in
    company it would depend on who else was in the group.
    """
    metrics: list[Metric] = [one.make({}) for name, one in discover(METRICS).items() if name not in TIMES]
    found: dict[str, list[Floats]] = {metric.name: [] for metric in metrics}
    for copy in range(seeds.size):
        alone = _only(trace, np.flatnonzero(trace.flows.live[:, copy]), copy)
        for metric in metrics:
            found[metric.name].append(metric(alone, bank))
    values = {name: np.concatenate(of_copies) for name, of_copies in found.items()}
    return labelled(values, bank, trace.flows.scenario[0], method=method, seeds=seeds)


def _only[T](record: T, rows: Ints, copy: int) -> T:
    """The same record, whatever it is made of, with some rows of a single copy."""
    part: Any = record
    if isinstance(part, np.ndarray):
        cut: Any = part[rows, copy : copy + 1]  # pyright: ignore[reportUnknownVariableType]
        return cut
    if is_dataclass(part):
        make: Any = type(part)
        return make(**{field.name: _only(getattr(part, field.name), rows, copy) for field in fields(part)})
    return record


def labelled(values: dict[str, Floats], bank: ScenarioBank, scenario: Ints, *, method: str, seeds: Ints) -> pl.DataFrame:
    """Values by metric, [N] each, with the labels of the scenario and of the seed of every copy."""
    schema = {"method": pl.String, "seed": pl.Int64, "scenario": pl.String, "community": pl.String, "block": pl.String}
    repeated = [int(g) for g in scenario] * len(values)
    return pl.DataFrame(
        {
            "method": [method] * len(repeated),
            "seed": np.tile(seeds, len(values)),
            "scenario": [bank.ids[g] for g in repeated],
            "community": ["+".join(bank.homes[g]) for g in repeated],
            "block": [bank.blocks[g] for g in repeated],
            "metric": [name for name in values for _ in scenario],
            "value": np.concatenate([*values.values(), np.zeros(0)]),
        },
        schema=schema | {"metric": pl.String, "value": pl.Float64},
    )
