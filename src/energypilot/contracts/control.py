"""What a control may know and what it may ask for."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.contracts.scenario import ScenarioBank


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Outlook:
    """Forecast of the next H rows. Index 0 is the row being decided, whose load and sun nobody has measured yet."""

    load_kw: Floats  # [N, B, H]
    pv_kw: Floats  # [N, B, H]
    buy: Floats  # [N, H]
    sell: Floats  # [N, H]
    co2_kg: Floats  # [N, H]
    plugged: Bools  # [N, B, D, H]
    arrival_kwh: Floats  # [N, B, D, H] NaN except where a new session starts after index 0
    target_kwh: Floats  # [N, B, D, H]
    departs: Bools  # [N, B, D, H]


class Forecaster(Protocol):
    """The only door to the future. A causal one never reads measured rows from ``row`` onwards.

    A horizon longer than what the bank keeps after ``last_row`` is filled by repeating the last day it has.
    """

    @property
    def causal(self) -> bool: ...

    def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook: ...


class ForecasterFactory(Protocol):
    """What the component of a forecast builds: something that still needs to know the bank."""

    def __call__(self, bank: ScenarioBank) -> Forecaster: ...


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BatteryView:
    stored_kwh: Floats  # [N, B]
    floor_kwh: Floats  # [N, B]
    full_kwh: Floats  # [N, B] capacity left after wear
    power_kw: Floats  # [N, B]
    efficiency: Floats  # [N, B] round trip at full power
    wear_price: Floats  # [N, B] cost of each kWh that enters or leaves


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DeviceView:
    plugged: Bools  # [N, B, D]
    stored_kwh: Floats  # [N, B, D]
    target_kwh: Floats  # [N, B, D]
    capacity_kwh: Floats  # [N, B, D]
    rows_left: Ints  # [N, B, D] declared, this row included
    import_kw: Floats  # [N, B, D]
    export_kw: Floats  # [N, B, D]
    least_kw: Floats  # [N, B, D]
    efficiency: Floats  # [N, B, D]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class View:
    """Facts available when the row starts: clock and price now, measurements of the previous row."""

    step_hours: float
    scenario: Ints  # [N]
    row: Ints  # [N]
    hour_of_day: Floats  # [N]
    day_of_week: Ints  # [N]
    day_of_year: Ints  # [N]
    buy: Floats  # [N]
    sell: Floats  # [N]
    last_load_kw: Floats  # [N, B] NaN when the measurement is lost
    last_pv_kw: Floats  # [N, B]
    last_net_kw: Floats  # [N, B]
    last_co2_kg: Floats  # [N]
    last_outdoor_c: Floats  # [N]
    peak_kw: Floats  # [N, B] highest mean power of the billing period so far
    peak_price: Floats  # [N] monthly charge for each kW of peak
    peak_floor_kw: Floats  # [N] peak that is paid in any case
    peak_share: Floats  # [N] part of the monthly charge that this period pays
    period_rows_left: Ints  # [N]
    batteries: BatteryView
    devices: DeviceView
    home_import_kw: Floats  # [N, B]
    home_export_kw: Floats  # [N, B]
    community_import_kw: Floats  # [N]
    community_export_kw: Floats  # [N]
    forecaster: Forecaster
    history: Callable[[int], tuple[Floats, Floats]] | None = None  # load and sun [N, B, k] of the last k rows, oldest first

    def outlook(self, horizon: int) -> Outlook:
        return self.forecaster.outlook(self.scenario, self.row, horizon)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Order:
    """Request for one row. The inverter follows the meter of its home inside [battery_low_kw, battery_high_kw]."""

    battery_low_kw: Floats  # [N, B]
    battery_high_kw: Floats  # [N, B]
    device_kw: Floats  # [N, B, D]
    trusted: Bools  # [N] False when the control sees something it was not prepared for


class Controller(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def causal(self) -> bool: ...

    def reset(self, copies: Ints, seed: int) -> None:
        """The given copies begin an episode; the rest go on. The first call names every copy."""
        ...

    def act(self, view: View) -> Order: ...


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Plan:
    """Whole scenarios planned with the future known. Following it gives a bound that can be reached, never a rival.

    ``controllers/follow.py`` turns it into a control. It aims at the stored energy, not at the power, so that the
    errors of a simpler model do not add up.
    """

    power_kw: Floats  # [G, T, B, U]
    stored_kwh: Floats  # [G, T, B, U] at the end of every row
    objective: Floats  # [G] in money, as the oracle counts it


class Oracle(Protocol):
    @property
    def name(self) -> str: ...

    def solve(self, bank: ScenarioBank) -> Plan: ...
