"""Fitted Q evaluation. Five fits learn from the record what the policy would obtain, and say it for every start."""

from typing import TYPE_CHECKING

from energypilot.estimation._reading import EvidenceSettings, FromEvidence
from energypilot.estimation.types import Estimator
from energypilot.registry import Component

if TYPE_CHECKING:
    from torch import Tensor


class FittedQ(FromEvidence):
    name = "fitted-q"
    weighs = False

    def windows(self, log_weight: "Tensor", what: "Tensor", q: "Tensor", v: "Tensor", week: "Tensor") -> "Tensor":
        return v[:, 0]


COMPONENT = Component("fitted-q", EvidenceSettings, FittedQ)
_contract: type[Estimator] = FittedQ
