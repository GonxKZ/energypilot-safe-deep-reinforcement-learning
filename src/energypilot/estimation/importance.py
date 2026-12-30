"""Per-decision importance sampling. What the record obtained counts as much as the policy would have done the same."""

from math import nan
from typing import TYPE_CHECKING

from energypilot.estimation._reading import EvidenceSettings, FromEvidence
from energypilot.estimation.types import Estimator
from energypilot.registry import Component

if TYPE_CHECKING:
    from torch import Tensor


class WeightedSettings(EvidenceSettings):
    normalized: bool = True  # the weights of every row add up to one: a small bias for much less noise


class Importance(FromEvidence):
    name = "importance"
    weighs = True

    def __init__(self, settings: WeightedSettings) -> None:
        super().__init__(settings)
        self._normalized = settings.normalized

    def windows(self, log_weight: "Tensor", what: "Tensor", q: "Tensor", v: "Tensor", week: "Tensor") -> "Tensor":
        from energypilot.estimation._weights import corrected

        if self._normalized and log_weight.isneginf().all(0).any():  # nobody is left to share out the whole weight
            return what.new_full(what.shape[:1], nan)
        return corrected(log_weight, what, 0 * what, 0 * what, week, normalized=self._normalized)


COMPONENT = Component("importance", WeightedSettings, Importance)
_contract: type[Estimator] = Importance
