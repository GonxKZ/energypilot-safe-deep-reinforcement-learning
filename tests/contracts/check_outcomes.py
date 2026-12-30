"""What an indicator has to fulfil."""

from dataclasses import fields, is_dataclass, replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from energypilot.contracts.arrays import Ints
from energypilot.contracts.outcomes import Metric
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.simulation.episode import run_episodes
from tests.contracts.pieces import boxes, community, rule, simulate


def check_metric(metric: Metric, bank: ScenarioBank | None = None) -> None:
    """One value per copy, whatever the others do and however long they last. NaN means that it does not apply."""
    bank = bank or uneven()
    copies = len(bank.ids)
    trace = run_episodes(simulate(bank), rule("self-consumption"), boxes())
    assert metric.name
    assert metric.better in {"lower", "higher"}

    values = metric(trace, bank)

    assert values.shape == (copies,), f"{metric.name} gives {values.shape} values for {copies} copies"
    assert not np.isinf(values).any(), f"{metric.name} is infinite"
    alone = np.concatenate([metric(only(trace, copy), bank) for copy in range(copies)])
    np.testing.assert_allclose(values, alone, rtol=1e-9, atol=1e-9, err_msg=f"{metric.name} of a copy depends on the others")


def uneven() -> ScenarioBank:
    """Four communities of three days, but the second one ends a day before. In a trace it waits for the others."""
    bank = community(scenarios=4, days=3)
    return replace(bank, last_row=bank.last_row - np.array([0, 24, 0, 0]))


def only(trace: StepRecord, copy: int) -> StepRecord:
    """The same trace with a single copy, and only while its scenario lasts."""
    alone: StepRecord = _cut(trace, np.flatnonzero(trace.flows.live[:, copy]), copy)
    return alone


def _cut(part: Any, rows: Ints, copy: int) -> Any:
    if isinstance(part, np.ndarray):
        return cast("NDArray[Any]", part)[rows, copy : copy + 1]
    if is_dataclass(part) and not isinstance(part, type):
        return type(part)(**{field.name: _cut(getattr(part, field.name), rows, copy) for field in fields(part)})
    return part
