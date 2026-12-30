"""The state a control moves, the result of one row and the simulator that produces it."""

from dataclasses import dataclass
from typing import Protocol

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.contracts.control import Order, View
from energypilot.contracts.safety import PowerLimits, Ruling
from energypilot.contracts.scenario import ScenarioBank


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Start:
    """Where each copy begins. The optional fields default to the values written in the bank."""

    scenario: Ints  # [n]
    row: Ints | None = None  # [n]
    battery_kwh: Floats | None = None  # [n, B]
    peak_kw: Floats | None = None  # [n, B]


@dataclass(slots=True, kw_only=True, eq=False)
class CommunityState:
    """Everything the actions change. Together with (scenario, row) it is enough to rebuild an observation."""

    scenario: Ints  # [N]
    row: Ints  # [N]
    battery_kwh: Floats  # [N, B]
    battery_full_kwh: Floats  # [N, B]
    device_kwh: Floats  # [N, B, D]
    net_kw: Floats  # [N, B] of the previous row
    peak_kw: Floats  # [N, B]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Flows:
    """What happened during the row. ``live`` is False for copies whose scenario was already over."""

    step_hours: float
    scenario: Ints  # [N]
    row: Ints  # [N]
    live: Bools  # [N]
    load_kw: Floats  # [N, B]
    pv_kw: Floats  # [N, B]
    unit_kw: Floats  # [N, B, U] power that really flowed, at the meter
    net_kw: Floats  # [N, B] load - pv + units
    unserved_kwh: Floats  # [N, B] demand left without supply during a power cut
    battery_kwh: Floats  # [N, B] at the end of the row
    battery_full_kwh: Floats  # [N, B]
    device_kwh: Floats  # [N, B, D] at the end of the row
    departed: Bools  # [N, B, D] a session ended with this row
    missing_kwh: Floats  # [N, B, D] below what was asked for and reachable; 0 unless departed
    impossible_kwh: Floats  # [N, B, D] asked for but out of reach since the arrival
    net_before_kw: Floats  # [N, B] of the previous row
    peak_before_kw: Floats  # [N, B]
    buy: Floats  # [N]
    sell: Floats  # [N]
    co2_kg: Floats  # [N]
    home_import_kw: Floats  # [N, B]
    community_import_kw: Floats  # [N]
    # At the start of the row: with ``net_before_kw`` and ``peak_before_kw``, all that is needed to rebuild the state. Every
    # simulator writes them. They are None only in flows made by hand.
    battery_before_kwh: Floats | None = None  # [N, B]
    battery_full_before_kwh: Floats | None = None  # [N, B]
    device_before_kwh: Floats | None = None  # [N, B, D] with what a device that has just come brings


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StepRecord:
    """One row of an episode. In a trace every array carries one more axis in front, the row of the episode."""

    order: Order
    requested_kw: Floats  # [N, B, U]
    ruling: Ruling
    flows: Flows
    decision_ms: Floats  # [N] time of the control divided among the copies; latencies are measured with one community


class Simulator(Protocol):
    """Physics behind the loop: the batched kernel to train and CityLearn to judge."""

    @property
    def bank(self) -> ScenarioBank: ...

    @property
    def state(self) -> CommunityState: ...

    def place(self, copies: Ints, start: Start) -> None:
        """Move the given copies to a new beginning and leave the others alone."""
        ...

    def view(self) -> View: ...

    def request(self, order: Order) -> Floats:
        """Power of every unit after following the meter, faults included. Does not change the state."""
        ...

    def limits(self) -> PowerLimits: ...

    def advance(self, order: Order, power_kw: Floats) -> Flows: ...
