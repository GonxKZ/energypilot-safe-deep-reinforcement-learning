"""The check of the indicators catches the ones that mix the copies, count what is over or explode."""

from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats
from energypilot.contracts.outcomes import Metric
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Flows, StepRecord
from tests.contracts.check_outcomes import check_metric


class Missing:
    """The smallest indicator that is useful for something."""

    name = "missing-energy"
    unit = "kWh"
    better: Literal["lower", "higher"] = "lower"

    def __call__(self, trace: StepRecord, bank: ScenarioBank) -> Floats:
        total: Floats = trace.flows.missing_kwh.sum((0, 2, 3))
        return total


def test_one_value_for_each_copy_is_fine_and_it_may_not_apply() -> None:
    class Absent(Missing):
        def __call__(self, trace: StepRecord, bank: ScenarioBank) -> Floats:
            return np.full(trace.flows.live.shape[1], np.nan)

    check_metric(Missing())
    check_metric(Absent())


ODD_VALUES: list[tuple[Callable[[Flows], Floats], str]] = [
    (lambda flows: flows.net_kw.mean((0, 2)) - flows.net_kw.mean(), "of a copy depends on the others"),
    (lambda flows: flows.net_kw.sum((0, 2)), "of a copy depends on the others"),  # also after its scenario is over
    (lambda flows: flows.step_hours * np.full(flows.live.shape[1], len(flows.live)), "of a copy depends on the others"),
    (lambda flows: flows.net_kw.mean((0, 2)) / 0.0, "is infinite"),
    (lambda flows: flows.net_kw.mean(0), "values for 4 copies"),
]


@pytest.mark.parametrize(("value", "message"), ODD_VALUES)
def test_one_that_mixes_the_copies_or_explodes_is_caught(value: Callable[[Flows], Floats], message: str) -> None:
    class Odd(Missing):
        def __call__(self, trace: StepRecord, bank: ScenarioBank) -> Floats:
            with np.errstate(divide="ignore"):
                return value(trace.flows)

    with pytest.raises(AssertionError, match=message):
        check_metric(Odd())


_metric: type[Metric] = Missing
