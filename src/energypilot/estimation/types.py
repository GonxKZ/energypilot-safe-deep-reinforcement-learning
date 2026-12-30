"""What an estimator says of a policy that it never sees acting."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:  # they bring PyTorch, and the list of components has to open without it
    from energypilot.contracts.learning import Policy, Trajectories


@dataclass(frozen=True, slots=True, kw_only=True)
class Estimate:
    """The value comes even with the second verdict, to be able to count how often it is wrong. Nobody should use it then."""

    value: float  # NaN if there is none
    low: float
    high: float
    verdict: Literal["reliable", "no reliable estimate"]
    signals: Mapping[str, float]  # effective_sample, outside, distance and disagreement
    reasons: tuple[str, ...] = ()  # of the second verdict


class Estimator(Protocol):
    @property
    def name(self) -> str: ...

    def estimate(self, data: "Trajectories", policy: "Policy", member: int, *, budget: int | None = None) -> Estimate:
        """Value per window of the reward or, with ``budget``, of that service budget. Interval over calendar weeks."""
        ...
