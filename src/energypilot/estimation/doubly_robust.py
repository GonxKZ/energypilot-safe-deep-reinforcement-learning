"""What the fits expect, corrected with the weights. It is right if either the fits or the density are."""

from typing import TYPE_CHECKING

from energypilot.estimation._reading import FromEvidence
from energypilot.estimation.importance import WeightedSettings
from energypilot.estimation.types import Estimator
from energypilot.registry import Component

if TYPE_CHECKING:
    from torch import Tensor


class DoublyRobust(FromEvidence):
    name = "doubly-robust"
    weighs = True

    def __init__(self, settings: WeightedSettings) -> None:
        super().__init__(settings)
        self._normalized = settings.normalized

    def windows(self, log_weight: "Tensor", what: "Tensor", q: "Tensor", v: "Tensor", week: "Tensor") -> "Tensor":
        from energypilot.estimation._weights import corrected

        return corrected(log_weight, what, q, v, week, normalized=self._normalized)


COMPONENT = Component("doubly-robust", WeightedSettings, DoublyRobust)
_contract: type[Estimator] = DoublyRobust
