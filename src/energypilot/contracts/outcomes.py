"""Money, service and metrics computed from what happened, never inside the simulator."""

from dataclasses import dataclass
from typing import Literal, Protocol

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RewardTerms:
    """Every term in money, positive when it is good for the home."""

    energy: Floats  # [N, B] saving over the same row with battery and devices idle
    carbon: Floats  # [N, B]
    wear: Floats  # [N, B]
    peak: Floats  # [N, B]
    ramp: Floats  # [N, B]
    service: Floats  # [N, B] fixed price of the energy a device or a home missed
    correction: Floats  # [N, B] weight of the distance between request and execution

    def total(self) -> Floats:
        return self.energy + self.carbon + self.wear + self.peak + self.ramp + self.service + self.correction


class RewardModel(Protocol):
    def terms(self, record: StepRecord, bank: ScenarioBank) -> RewardTerms: ...


class ConstraintModel(Protocol):
    @property
    def names(self) -> tuple[str, ...]: ...

    def costs(self, record: StepRecord) -> Floats:
        """Use of every budget in this row, [N, B, M], never negative. The shield also calls it, and has no bank."""
        ...


class Metric(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def unit(self) -> str: ...

    @property
    def better(self) -> Literal["lower", "higher"]: ...

    def __call__(self, trace: StepRecord, bank: ScenarioBank) -> Floats:
        """One value per copy, [N]. NaN means that the metric does not apply."""
        ...
