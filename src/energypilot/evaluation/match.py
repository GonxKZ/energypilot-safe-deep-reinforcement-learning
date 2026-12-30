"""Every candidate plays every scenario of a bank."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Controller, ForecasterFactory, Oracle, Plan
from energypilot.contracts.safety import SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.controllers.follow import Follow
from energypilot.evaluation._processes import processes as start
from energypilot.evaluation.candidate import CONTROLLERS, FORECASTING, ORACLES, SAFETY, Candidate
from energypilot.evaluation.example import week_of
from energypilot.evaluation.scoring import labelled, score
from energypilot.metrics._indicator import weeks
from energypilot.provenance import memory_mb
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes

type Plans = Mapping[str, Plan]


@dataclass(frozen=True, slots=True, eq=False)
class Match:
    scores: pl.DataFrame  # a row for each method, seed, scenario and metric
    week: pl.DataFrame  # the first week of the first scenario, row by row, of every method
    largest_process_mb: int | None  # the most that one of those that played had at once, if the system tells it


@dataclass(frozen=True, slots=True, eq=False)
class _Table:
    """What every group needs, and each process receives once."""

    bank: ScenarioBank
    candidates: Sequence[Candidate]
    plans: Plans
    seed: int


@dataclass(frozen=True, slots=True, eq=False)
class _Part:
    """What a group leaves."""

    scores: pl.DataFrame
    week: pl.DataFrame | None  # only the group that has the first scenario
    memory_mb: int | None


def evaluate(
    bank: ScenarioBank,
    candidates: Sequence[Candidate],
    *,
    processes: int = 1,
    copies: int = 64,
    seed: int = 0,
    plans: Plans | None = None,
) -> pl.DataFrame:
    """The rows of ``score`` for every candidate, in the same order and with the same digits however they are shared out.

    ``copies`` limits how many communities go together, which is what takes memory, and ``processes`` how many groups are
    played at once. A group holds the same scenarios for every seed: first all those of the first seed, then those of the
    second. So a control with one network per seed splits its copies in equal parts and each label belongs to its network.
    That is also why a group never has fewer copies than its control has seeds.
    """
    return match(bank, candidates, processes=processes, copies=copies, seed=seed, plans=plans).scores


def match(
    bank: ScenarioBank,
    candidates: Sequence[Candidate],
    *,
    processes: int = 1,
    copies: int = 64,
    seed: int = 0,
    plans: Plans | None = None,
) -> Match:
    """What ``evaluate`` gives and, besides, a week of example. The plans of the oracles are made here if nobody did it."""
    names = [candidate.method for candidate in candidates]
    for name in names:
        if names.count(name) > 1:
            raise ValueError(f"{name!r} is the name of two candidates")
    table = _Table(bank, candidates, solve(bank, candidates) if plans is None else plans, seed)
    groups = [(who, some) for who, one in enumerate(candidates) for some in _groups(len(bank.ids), copies // len(one.seeds))]
    if processes == 1:
        parts = [_play_group(table, who, some) for who, some in groups]
    else:
        with start(processes, _sit_down, table) as pool:
            parts = list(pool.map(_play_here, *zip(*groups, strict=True)))
    order = [pl.col("method").cast(pl.Enum(names)), pl.col("seed"), pl.col("scenario").cast(pl.Enum(bank.ids))]
    return Match(
        scores=pl.concat([part.scores for part in parts]).sort(order, maintain_order=True),
        week=pl.concat([part.week for part in parts if part.week is not None]),
        largest_process_mb=max((part.memory_mb for part in parts if part.memory_mb), default=None),
    )


def solve(bank: ScenarioBank, candidates: Sequence[Candidate]) -> dict[str, Plan]:
    """The plan of every oracle, by the name of its candidate."""
    plans: dict[str, Plan] = {}
    for candidate in candidates:
        if candidate.oracle:
            oracle: Oracle = candidate.control.make(ORACLES)
            plans[candidate.method] = oracle.solve(bank)
    return plans


def play(
    bank: ScenarioBank, candidate: Candidate, scenarios: Ints, *, plan: Plan | None = None, seed: int = 0
) -> tuple[StepRecord, SafetyLayer]:
    """The trace of some scenarios, seed after seed, and the safety layer that watched it."""
    control: Controller = Follow(plan, candidate.method) if plan else candidate.control.make(CONTROLLERS)
    fallback: Controller | None = candidate.fallback.make(CONTROLLERS) if candidate.fallback else None
    forecaster: ForecasterFactory = candidate.forecaster.make(FORECASTING)
    layer: SafetyLayer = candidate.safety.make(SAFETY)
    everyone = np.tile(scenarios, len(candidate.seeds))
    simulator = BatchSimulator(bank, forecaster(bank), everyone.size)
    return run_episodes(simulator, control, layer, fallback=fallback, scenarios=everyone, seed=seed), layer


def _groups(scenarios: int, together: int) -> Iterator[Ints]:
    step = max(together, 1)
    for first in range(0, scenarios, step):
        yield np.arange(first, min(first + step, scenarios))


def _play_group(table: _Table, who: int, some: Ints) -> _Part:
    bank, candidate = table.bank, table.candidates[who]
    trace, layer = play(bank, candidate, some, plan=table.plans.get(candidate.method), seed=table.seed)
    seeds = np.repeat(np.asarray(candidate.seeds), some.size)
    scores = score(trace, bank, method=candidate.method, seeds=seeds)
    # The layer counts its alarms, and a trace knows nothing about them.
    raised = np.bincount([alarm.copy for alarm in layer.alarms], minlength=seeds.size) / weeks(trace)
    alarms = labelled({"alarms": raised}, bank, trace.flows.scenario[0], method=candidate.method, seeds=seeds)
    week = week_of(trace, bank, candidate.method) if some[0] == 0 else None
    return _Part(pl.concat([scores, alarms]), week, memory_mb())


_seated: list[_Table] = []  # in a process of the pool, the only thing that every group shares


def _sit_down(table: _Table) -> None:
    _seated[:] = [table]


def _play_here(who: int, some: Ints) -> _Part:
    return _play_group(_seated[0], who, some)
