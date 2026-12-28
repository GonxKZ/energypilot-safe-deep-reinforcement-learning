"""Limits of the equipment and of the connection, and the layer that enforces them."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.contracts.control import Order, View

if TYPE_CHECKING:
    from energypilot.contracts.simulation import StepRecord


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PowerLimits:
    """Room for the units during this row, with the load and the sun of the row already subtracted."""

    unit_low_kw: Floats  # [N, B, U] what the equipment can do, never above ``unit_high_kw``
    unit_high_kw: Floats  # [N, B, U]
    deadline_low_kw: Floats  # [N, B, D] least power that still reaches the target by the declared departure
    home_low_kw: Floats  # [N, B] for the sum of the units of a home
    home_high_kw: Floats  # [N, B]
    community_low_kw: Floats  # [N] for the sum of all the units
    community_high_kw: Floats  # [N]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SafetyCase:
    view: View
    order: Order
    requested_kw: Floats  # [N, B, U] after following the meter
    fallback_kw: Floats | None  # [N, B, U] what the fallback control would do
    limits: PowerLimits


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Ruling:
    power_kw: Floats  # [N, B, U] what the equipment is told to do
    distance_kw: Floats  # [N] Euclidean distance to the request
    residual_kw: Floats  # [N] excess over the limits that no admissible power avoids
    replaced: Bools  # [N] the fallback decided


@dataclass(frozen=True, slots=True, kw_only=True)
class Alarm:
    signal: str
    copy: int
    row: int
    value: float
    threshold: float
    effect: Literal["count", "warn", "fallback"]


class SafetyLayer(Protocol):
    @property
    def needs_fallback(self) -> bool: ...

    @property
    def alarms(self) -> Sequence[Alarm]: ...

    def reset(self, copies: Ints) -> None:
        """The given copies begin an episode; the rest go on. The first call names every copy."""
        ...

    def rule(self, case: SafetyCase) -> Ruling: ...

    def observe(self, record: "StepRecord") -> None: ...
