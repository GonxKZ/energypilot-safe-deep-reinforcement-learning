"""The price that a learner pays for each budget, for each kilowatt-hour that it spends.

Every network has its own, and it is corrected like the valve of a tank: by the present excess, by the accumulated one and
by how fast it grows (Stooke, Achiam and Abbeel, 2020, https://arxiv.org/abs/2007.03964). Unlike the projection, this is
part of learning and guarantees nothing.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING

from pydantic import NonNegativeFloat, PositiveFloat

from energypilot.registry import Settings

if TYPE_CHECKING:
    from torch import Tensor


class MultiplierSettings(Settings):
    proportional: NonNegativeFloat = 0.25
    integral: NonNegativeFloat = 0.01
    derivative: NonNegativeFloat = 0.0
    most_accumulated: PositiveFloat = 1000.0  # with the usual ``integral``, a price of ten
    floor_kwh: PositiveFloat = 0.25  # a smaller budget is compared with this one, not to divide by almost nothing


class Multipliers:
    """``budgets`` [S, M] is what each network may spend in a window. The prices live on its device and with its type."""

    def __init__(self, budgets: "Tensor", settings: MultiplierSettings) -> None:
        self._settings = settings
        self._budgets = budgets
        self._checked(budgets)
        self._accumulated = self._excess = budgets.new_zeros(budgets.shape)

    def update(self, spent: "Tensor") -> "Tensor":
        """Mean use of every budget in the last windows, [S, M], to the new prices, [S, M]."""
        gains = self._settings
        excess = (self._checked(spent) - self._budgets) / self._budgets.clamp(min=gains.floor_kwh)
        rise = (excess - self._excess).clamp(min=0.0)
        self._accumulated = (self._accumulated + excess).clamp(0.0, gains.most_accumulated)
        self._excess = excess
        price = gains.proportional * excess + gains.integral * self._accumulated + gains.derivative * rise
        return price.clamp(min=0.0)

    def state(self) -> "dict[str, Tensor]":
        return {"accumulated": self._accumulated, "excess": self._excess}

    def load_state(self, state: "Mapping[str, Tensor]") -> None:
        self._accumulated, self._excess = self._checked(state["accumulated"]), self._checked(state["excess"])

    def _checked(self, values: "Tensor") -> "Tensor":
        """A number that is not finite would stay in the accumulated excess for ever, and one of less would be shared."""
        if values.shape != self._budgets.shape or not values.isfinite().all():
            networks, budgets = self._budgets.shape
            raise ValueError(f"there has to be a finite number for each of the {networks} networks and {budgets} budgets")
        return values.to(self._budgets)
