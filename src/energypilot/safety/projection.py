"""The nearest power that respects every limit: of each unit, of each home and of the community.

It is exact and nothing in it is learned, so what it guarantees does not depend on who asks. docs/seguridad-de-control.md says
what that is, and docs/decisiones/0006 why it is done this way.
"""

from collections.abc import Sequence

import numpy as np

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.safety import Alarm, PowerLimits, Ruling, SafetyCase, SafetyLayer
from energypilot.contracts.simulation import StepRecord
from energypilot.registry import Component, Settings
from energypilot.safety._alarms import WATT, AlarmLog

HUGE_KW = 1e4  # no home has a unit of ten megawatts, so a larger number is as good as infinite


def project(
    requested_kw: Floats, limits: PowerLimits, *, deadline: bool, least_kw: Floats | None = None
) -> tuple[Floats, Floats]:
    """Nearest admissible power [N, B, U] and what it still exceeds the limits by [N].

    When not everything fits, the first to give way are the deadlines, only by what does not fit. Then, the connection:
    that is the excess. The equipment, never. If two limits contradict each other, the most rules over the least.

    ``least_kw`` [N, B, D] is what each charger needs to start. If less is left for one, it stops and the others share its
    room, so everything that comes out of here flows. A rule says which ones stop. When the homes have to consume, another
    choice may exceed less.
    """
    # Numba takes a while to load, and whoever only lists the components does not need it.
    from energypilot.safety._nearest import nearest

    high = np.clip(limits.unit_high_kw, -HUGE_KW, HUGE_KW)
    low = np.minimum(np.clip(limits.unit_low_kw, -HUGE_KW, HUGE_KW), high)
    due = limits.deadline_low_kw if deadline else np.full(limits.deadline_low_kw.shape, -np.inf)
    # A device whose equipment does not let it stop has nothing to choose.
    least = np.zeros(due.shape) if least_kw is None else np.where(low[..., 1:] > 0.0, 0.0, least_kw)
    power, excess = nearest(
        _ready(np.clip(np.nan_to_num(requested_kw), -HUGE_KW, HUGE_KW)),
        (_ready(low), _ready(high)),
        (_ready(limits.home_low_kw), _ready(limits.home_high_kw)),
        (_ready(limits.community_low_kw), _ready(limits.community_high_kw)),
        _ready(due),
        _ready(least),
    )
    # Only something if the limits of a unit contradict each other or are beyond every sense.
    of_units = np.maximum(limits.unit_low_kw - power, 0.0) + np.maximum(power - limits.unit_high_kw, 0.0)
    return power, np.maximum(excess, of_units.sum((1, 2)))


def _ready(values: Floats) -> Floats:
    """The same numbers with the memory layout the search is compiled for. With any other, numba would compile it again."""
    return np.require(values, np.float64, ["C", "W"])


def distance_kw(power_kw: Floats, requested_kw: Floats) -> Floats:
    """Euclidean distance [N] from what was asked for to what is done. What is not a number asked for nothing."""
    with np.errstate(over="ignore"):  # a request of 1e300 kW is infinitely far away
        return np.sqrt(((power_kw - np.nan_to_num(requested_kw)) ** 2).sum((-1, -2)))


def late_kw(power_kw: Floats, limits: PowerLimits) -> Floats:
    """Power [N] that the devices lack to be ready in time."""
    return np.maximum(limits.deadline_low_kw - power_kw[..., 1:], 0.0).sum((-1, -2))


class ProjectionSettings(Settings):
    deadline: bool = False  # keep every device above the least power that still gets it ready in time


class Projection:
    needs_fallback = False

    def __init__(self, settings: ProjectionSettings) -> None:
        self._deadline = settings.deadline
        self._log = AlarmLog()
        self._late_kw = np.zeros(0)

    @property
    def alarms(self) -> Sequence[Alarm]:
        """The deadlines that did not fit, one alarm for each row. Without ``deadline`` there are none."""
        return self._log.alarms

    def reset(self, copies: Ints) -> None:
        self._log.reset(copies)

    def rule(self, case: SafetyCase) -> Ruling:
        power, excess = project(case.requested_kw, case.limits, deadline=self._deadline, least_kw=case.view.devices.least_kw)
        self._late_kw = late_kw(power, case.limits)
        return Ruling(
            power_kw=power,
            distance_kw=distance_kw(power, case.requested_kw),
            residual_kw=excess,
            replaced=np.zeros(power.shape[0], np.bool_),
        )

    def observe(self, record: StepRecord) -> None:
        if self._deadline:
            self._log.watch(record.flows, "deadline", "count", self._late_kw, WATT)


COMPONENT = Component("projection", ProjectionSettings, Projection)
_contract: type[SafetyLayer] = Projection
