"""How long a control takes to decide: one community at a time, one thread and nothing else in the process."""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import polars as pl

from energypilot.contracts.outcomes import Metric
from energypilot.contracts.scenario import ScenarioBank
from energypilot.evaluation._processes import processes
from energypilot.evaluation.candidate import Candidate
from energypilot.evaluation.match import play
from energypilot.evaluation.scoring import METRICS, TIMES, labelled
from energypilot.metrics._indicator import HOURS_OF_A_WEEK
from energypilot.registry import discover


def latency(bank: ScenarioBank, candidates: Sequence[Candidate], *, seed: int = 0) -> pl.DataFrame:
    """Median and 95th percentile of the first week of the first scenario, in milliseconds per decision and home.

    An oracle decides nothing, and several networks at once would share the time among them, so neither of them is timed.
    The numbers depend on the machine: a run saves which one it was and the frequency it had.
    """
    timed = [one for one in candidates if not one.oracle and len(one.seeds) == 1]
    with processes(1, _nothing) as pool:
        rows = [pool.submit(_time, bank, one, seed).result() for one in timed]
    return pl.concat([labelled({}, bank, np.zeros(0, np.int64), method="", seeds=np.zeros(0, np.int64)), *rows])


def _nothing() -> None:
    pass


def _time(bank: ScenarioBank, candidate: Candidate, seed: int) -> pl.DataFrame:
    first = np.zeros(1, np.int64)
    week = replace(bank, last_row=np.minimum(bank.last_row, bank.first_row + round(HOURS_OF_A_WEEK / bank.step_hours)))
    trace, _ = play(week, candidate, first, seed=seed)
    metrics: list[Metric] = [discover(METRICS)[name].make({}) for name in TIMES]
    values = {metric.name: metric(trace, week) for metric in metrics}
    return labelled(values, bank, first, method=candidate.method, seeds=np.asarray(candidate.seeds))
