"""The value of an indicator by its name, as a configuration would ask for it."""

from collections.abc import Sequence

import numpy as np
from pydantic import JsonValue

from energypilot.contracts.outcomes import Metric
from energypilot.contracts.safety import Ruling, SafetyCase, SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.registry import Choice
from energypilot.safety.boxes import Boxes
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes
from tests.contracts.doubles import NoForecast, Scripted


def measure(name: str, trace: StepRecord, bank: ScenarioBank, **settings: JsonValue) -> list[float]:
    metric: Metric = Choice(name=name, settings=settings).make("energypilot.metrics")
    return metric(trace, bank).tolist()


class Part(Boxes):
    """A layer that only executes a part of what it is asked for, a different one in each row."""

    def __init__(self, parts: Sequence[float]) -> None:
        self._parts = iter(parts)

    def rule(self, case: SafetyCase) -> Ruling:
        part = next(self._parts)
        power = part * case.requested_kw
        distance = np.sqrt(((power - case.requested_kw) ** 2).sum((-1, -2)))
        nothing = np.zeros(distance.shape)
        return Ruling(power_kw=power, distance_kw=distance, residual_kw=nothing, replaced=np.full(distance.shape, part == 0.0))


def play_with(layer: SafetyLayer, bank: ScenarioBank, script: list[tuple[float, float]]) -> StepRecord:
    """One copy of each scenario. Every row of ``script`` is the power asked from battery and car of every home, in kW."""
    return run_episodes(BatchSimulator(bank, NoForecast(), len(bank.ids)), Scripted(script), layer)
