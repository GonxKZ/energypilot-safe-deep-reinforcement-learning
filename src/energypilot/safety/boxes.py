"""Only the limits of each unit, as if the equipment protected itself. It is what a better layer is measured against.

Homes and community may still exceed theirs. The layer does not avoid it, but ``residual_kw`` says by how much.
"""

from collections.abc import Sequence

import numpy as np

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.safety import Alarm, PowerLimits, Ruling, SafetyCase, SafetyLayer
from energypilot.contracts.simulation import StepRecord
from energypilot.registry import Component, Settings


def excess_kw(power_kw: Floats, limits: PowerLimits) -> Floats:
    """Power [N] that would have to change for homes and community to respect their limits."""
    home = power_kw.sum(-1)
    community = home.sum(-1)
    of_homes = np.maximum(home - limits.home_high_kw, 0.0) + np.maximum(limits.home_low_kw - home, 0.0)
    of_community = np.maximum(community - limits.community_high_kw, 0.0) + np.maximum(limits.community_low_kw - community, 0.0)
    return np.maximum(of_homes.sum(-1), of_community)


class Boxes:
    needs_fallback = False

    @property
    def alarms(self) -> Sequence[Alarm]:
        return ()

    def reset(self, copies: Ints) -> None:
        pass

    def rule(self, case: SafetyCase) -> Ruling:
        power = np.clip(case.requested_kw, case.limits.unit_low_kw, case.limits.unit_high_kw)
        return Ruling(
            power_kw=power,
            distance_kw=np.sqrt(((power - case.requested_kw) ** 2).sum((-1, -2))),
            residual_kw=excess_kw(power, case.limits),
            replaced=np.zeros(power.shape[0], np.bool_),
        )

    def observe(self, record: StepRecord) -> None:
        pass


COMPONENT = Component("boxes", Settings, lambda _: Boxes())
_contract: type[SafetyLayer] = Boxes
