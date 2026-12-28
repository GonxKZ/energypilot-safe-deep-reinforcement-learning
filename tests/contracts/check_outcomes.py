"""What an indicator has to fulfil."""

from dataclasses import fields, is_dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from energypilot.contracts.outcomes import Metric
from energypilot.contracts.scenario import ScenarioBank
from energypilot.simulation.episode import run_episodes
from tests.contracts.pieces import boxes, community, rule, simulate


def check_metric(metric: Metric, bank: ScenarioBank | None = None) -> None:
    """One value per copy, whatever the others do. NaN means that it does not apply."""
    bank = bank or community(scenarios=4, days=3)
    copies = len(bank.ids)
    trace = run_episodes(simulate(bank), rule("self-consumption"), boxes())
    assert metric.name
    assert metric.better in {"lower", "higher"}

    values = metric(trace, bank)

    assert values.shape == (copies,), f"{metric.name} gives {values.shape} values for {copies} copies"
    assert not np.isinf(values).any(), f"{metric.name} is infinite"
    alone = np.concatenate([metric(only(trace, copy), bank) for copy in range(copies)])
    np.testing.assert_allclose(values, alone, rtol=1e-9, atol=1e-9, err_msg=f"{metric.name} of a copy depends on the others")


def only(trace: Any, copy: int) -> Any:
    """The same trace with a single copy."""
    if isinstance(trace, np.ndarray):
        return cast("NDArray[Any]", trace)[:, copy : copy + 1]
    if is_dataclass(trace) and not isinstance(trace, type):
        return type(trace)(**{field.name: only(getattr(trace, field.name), copy) for field in fields(trace)})
    return trace
