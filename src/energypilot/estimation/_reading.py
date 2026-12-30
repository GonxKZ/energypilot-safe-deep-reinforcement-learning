"""What the three estimators share: how they read the evidence and when they refuse to answer."""

from abc import ABC, abstractmethod
from math import isnan
from typing import TYPE_CHECKING, ClassVar

from pydantic import Field

from energypilot.estimation.types import Estimate
from energypilot.registry import Settings

if TYPE_CHECKING:
    from torch import Tensor

    from energypilot.contracts.learning import Policy, Trajectories
    from energypilot.estimation._evidence import Evidence


class NetworkSettings(Settings):
    """A linear regression over the functions that a network finds. It needs a graphics card, or patience."""

    steps: int = Field(default=10_000, ge=20, multiple_of=20)
    width: int = Field(default=64, ge=1)
    batch: int = Field(default=256, ge=1)  # rows of the record in a step
    rate: float = Field(default=1e-3, gt=0)  # at the start; it ends in a fiftieth
    follows: float = Field(default=0.03, gt=0, le=1)  # how much of the way to the network its copy goes in a step
    ridge: float = Field(default=1.0, gt=0)


class RegressionSettings(Settings):
    """A linear regression over functions drawn at random. It takes seconds, and falls behind when there is much to look at."""

    functions: int = Field(default=1000, ge=1)
    ridge: float = Field(default=10.0, gt=0)


class EvidenceSettings(Settings):
    seed: int = Field(default=0, ge=0)
    fits: int = Field(default=5, ge=2)  # their disagreement is one of the signals
    fit: NetworkSettings | RegressionSettings = NetworkSettings()
    draws: int = Field(default=8, ge=1)  # of what the policy would do in every state
    least_effective: float = Field(default=30.0, ge=0)  # windows, for whoever uses the weights
    most_outside: float = Field(default=0.10, ge=0, le=1)
    most_disagreement: float = Field(default=0.05, ge=0)  # of what the rule costs
    rule_cost: float = Field(default=1.0, gt=0)  # in a row and in the units of the reward, which is already divided by it


class FromEvidence(ABC):
    name: ClassVar[str]
    weighs: ClassVar[bool]  # whether it is worth nothing without a large enough effective sample

    def __init__(self, settings: EvidenceSettings) -> None:
        self._settings = settings

    @abstractmethod
    def windows(self, log_weight: "Tensor", what: "Tensor", q: "Tensor", v: "Tensor", week: "Tensor") -> "Tensor":
        """What every window [n] says about the total of ``what`` under the policy. The rest is [n, T]."""

    def estimate(self, data: "Trajectories", policy: "Policy", member: int, *, budget: int | None = None) -> Estimate:
        from energypilot.estimation._evidence import gather

        (evidence,) = gather(data, [(policy, member)], self._settings)
        return self.read(evidence, budget=budget)

    def read(self, evidence: "Evidence", *, budget: int | None = None) -> Estimate:
        """The same, for a policy whose evidence was already gathered. All its budgets and the three estimators share it."""
        from energypilot.estimation._weekly import weekly_interval

        what, limits = evidence.recorded(budget), self._settings
        q, v, wild = evidence.fitted(budget)
        rows, weeks = what.shape[1], evidence.data.week
        said = self.windows(evidence.log_ratio.cumsum(1), what, q.mean(0), v.mean(0), weeks)
        value, low, high = weekly_interval(said, weeks)

        starts = [weekly_interval(fit[:, 0], weeks)[0] for fit in v]
        reference = limits.rule_cost * rows if budget is None else abs(weekly_interval(what.sum(1), weeks)[0])
        signals = {
            "effective_sample": evidence.effective_sample,
            "outside": evidence.outside,
            "distance": evidence.distance,
            "disagreement": _over(max(starts) - min(starts), reference) if starts else float("nan"),
        }
        reasons = list[str]()
        if wild:
            reasons.append(f"{wild} of the {wild + len(v)} fits expect more than any window can give")
        if isnan(evidence.outside):
            reasons.append("the record has no density, so nothing says how far the policy goes from it")
        if evidence.outside > limits.most_outside:
            reasons.append(f"{evidence.outside:.0%} of what it does is outside the record; the most is {limits.most_outside:.0%}")
        if signals["disagreement"] > limits.most_disagreement:
            reasons.append(f"the fits disagree by {signals['disagreement']:.1%}; the most is {limits.most_disagreement:.1%}")
        if self.weighs and evidence.effective_sample < limits.least_effective:
            reasons.append(f"{evidence.effective_sample:.0f} effective windows; the least is {limits.least_effective:.0f}")
        return Estimate(
            value=value,
            low=low,
            high=high,
            verdict="no reliable estimate" if reasons else "reliable",
            signals=signals,
            reasons=tuple(reasons),
        )


def _over(part: float, whole: float) -> float:
    """What nobody spent leaves nothing to compare with: any disagreement is then too much."""
    return part / whole if whole else float("inf") if part else 0.0
