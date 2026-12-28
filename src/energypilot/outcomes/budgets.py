"""The two service budgets, in kWh. A learner pays for them with a multiplier and the shield watches them."""

import numpy as np
from pydantic import NonNegativeFloat

from energypilot.contracts.arrays import Floats
from energypilot.contracts.outcomes import ConstraintModel
from energypilot.contracts.simulation import StepRecord
from energypilot.registry import Settings


class Budgets(Settings):
    """What a home may use in a week. ``configs/budgets.yaml`` holds the values, taken from the rules that use the least."""

    service_kwh: NonNegativeFloat
    request_kwh: NonNegativeFloat


class ServiceBudgets:
    """``service_kwh``: what a device missed when it left, or a home during a cut, as long as somebody could have given it.

    ``request_kwh``: what the units were asked for above the limits of the connection, before any safety layer. A home
    answers for its own excess and for an equal part of the one that only appears when the homes are added up. What the
    demand exceeds alone does not count, because no unit could be blamed for it.
    """

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(Budgets.model_fields)

    def costs(self, record: StepRecord) -> Floats:
        f = record.flows
        alone = f.load_kw - f.pv_kw
        asked = alone + record.requested_kw.sum(-1)
        own = np.maximum(asked - np.maximum(f.home_import_kw, alone), 0.0)
        together = (asked - own).sum(-1) - np.maximum(f.community_import_kw, alone.sum(-1))
        shared = np.maximum(together, 0.0)[..., None] / alone.shape[-1]
        used = np.stack([f.missing_kwh.sum(-1) + f.unserved_kwh, (own + shared) * f.step_hours], -1)
        return np.where(f.live[..., None, None], used, 0.0)


_contract: type[ConstraintModel] = ServiceBudgets
