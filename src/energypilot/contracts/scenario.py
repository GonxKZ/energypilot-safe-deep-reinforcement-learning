"""Everything that happens to a community whatever the control does."""

from dataclasses import dataclass
from typing import Literal

from energypilot.contracts.arrays import Bools, Floats, Ints

type Split = Literal["synthetic", "train", "validation", "test"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Series:
    """Exogenous series. Row t covers [t, t + 1) steps; powers are means over the row."""

    hour_of_day: Floats  # [G, T] local hour at the start of the row, 0 <= h < 24
    day_of_week: Ints  # [G, T] Monday is 0
    day_of_year: Ints  # [G, T] 1 to 366
    load_kw: Floats  # [G, T, B] demand nobody controls
    pv_kw: Floats  # [G, T, B]
    outdoor_c: Floats  # [G, T] NaN when the source has no weather
    buy: Floats  # [G, T] price of a bought kWh
    sell: Floats  # [G, T] price of a sold kWh, never above ``buy``
    announced_rows: Ints  # [G, T] rows ahead, this one included, whose price is public
    co2_kg: Floats  # [G, T] kg of CO2 per bought kWh
    home_import_kw: Floats  # [G, T, B] contract limit; inf without one
    home_export_kw: Floats  # [G, T, B]
    community_import_kw: Floats  # [G, T]
    community_export_kw: Floats  # [G, T]
    period_rows_left: Ints  # [G, T] rows until the next billing period, this one included; then the peak starts again
    grid_up: Bools  # [G, T, B] False during a power cut
    pv_issued_kw: Floats  # [G, T, B] solar forecast issued the day before; only forecasters read it


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BatteryFleet:
    """One battery per home, with every attribute fixed so that nothing is drawn at run time."""

    capacity_kwh: Floats  # [G, B]
    power_kw: Floats  # [G, B]
    efficiency_scale: Floats  # [G, B] multiplies the round-trip curve
    start_kwh: Floats  # [G, B]
    usable_fraction: float
    self_discharge_per_hour: float
    capacity_loss: float  # kappa of the wear equation
    wear_price: Floats  # [G, B] cost of each kWh that enters or leaves; also of what a car gives back
    efficiency_curve: Floats  # [2, K] load fraction and round-trip efficiency
    charge_curve: Floats  # [2, K] state of charge and admitted fraction of the power
    discharge_curve: Floats  # [2, K]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DeviceSessions:
    """Cars and other flexible loads: an amount of energy asked for before a deadline."""

    kind: tuple[str, ...]  # [D] "car", "appliance"
    capacity_kwh: Floats  # [G, B, D]
    import_kw: Floats  # [G, B, D]
    export_kw: Floats  # [G, B, D] 0 unless the car can feed the home
    least_kw: Floats  # [G, B, D] a smaller order moves nothing
    efficiency: Floats  # [G, B, D] from the meter to the device, one way
    plugged: Bools  # [G, T, B, D]
    arrival_kwh: Floats  # [G, T, B, D] stored energy on the first row of a session, NaN elsewhere
    target_kwh: Floats  # [G, T, B, D] stored energy asked for at departure, 0 without a session
    reachable_kwh: Floats  # [G, T, B, D] most it can hold at the real departure, charging flat out since the arrival
    declared_rows: Ints  # [G, T, B, D] rows until the declared departure, this one included
    departs: Bools  # [G, T, B, D] last row in which the device is really plugged in


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Faults:
    """Failures of measurements and orders. Those of equipment and grid are already in the series."""

    meter_lost: Bools  # [G, T, B] the last measurement never arrives
    meter_frozen: Bools  # [G, T, B] the meter repeats its last good value
    order_held: Bools  # [G, T, B] the battery keeps its previous order
    order_delay: Ints  # [G, T, B] rows an order takes to reach the battery, 0 to 3
    battery_out: Bools  # [G, T, B]
    price_bias: Floats  # [G, T] multiplies the future prices shown to the control


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ScenarioBank:
    """G independent scenarios with the same number of homes, devices, rows and step length.

    There are at least 24 hours of rows before ``first_row`` and after ``last_row``: history for the forecasts and
    published prices for the horizon. They never belong to another split.

    The prices of the peak and of the wear live here, and not in the settings of the reward, because a tariff may lack
    a charge for the peak and because reward, metrics, rules and predictive control have to use the same numbers.
    """

    name: str
    split: Split
    step_hours: float
    ids: tuple[str, ...]  # [G]
    groups: tuple[str, ...]  # [G] label used to sample: "nominal", "randomized", "stage-1"...
    homes: tuple[tuple[str, ...], ...]  # [G][B]
    blocks: tuple[str, ...]  # [G] stretch of time it comes from; scenarios with the same label share weather and prices
    first_row: Ints  # [G] first decision
    last_row: Ints  # [G] one past the last decision
    peak_price: Floats  # [G] monthly charge for each kW of peak, 0 if the tariff has none
    peak_floor_kw: Floats  # [G] peak that is paid even if the home stays below it
    peak_share: Floats  # [G] part of the monthly charge that one billing period of the scenario pays
    series: Series
    batteries: BatteryFleet
    devices: DeviceSessions
    faults: Faults | None
    fingerprint: str  # SHA-256 of the sources and of the recipe
