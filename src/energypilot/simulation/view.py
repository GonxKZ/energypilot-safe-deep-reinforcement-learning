"""What a control can know when a row starts. The simulator shows it, and the observation of a learner is made from it."""

from functools import partial

import numpy as np

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import BatteryView, DeviceView, Forecaster, View
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import CommunityState
from energypilot.simulation.kernel import interpolate


def view_of(bank: ScenarioBank, forecaster: Forecaster, state: CommunityState) -> View:
    """Copies of the state and of the series of the bank: a view does not change when the simulator goes on."""
    series, batteries, devices = bank.series, bank.batteries, bank.devices
    g, t = state.scenario.copy(), state.row.copy()
    return View(
        step_hours=bank.step_hours,
        scenario=g,
        row=t,
        hour_of_day=series.hour_of_day[g, t],
        day_of_week=series.day_of_week[g, t],
        day_of_year=series.day_of_year[g, t],
        buy=series.buy[g, t],
        sell=series.sell[g, t],
        last_load_kw=series.load_kw[g, t - 1],
        last_pv_kw=series.pv_kw[g, t - 1],
        last_net_kw=state.net_kw.copy(),
        last_co2_kg=series.co2_kg[g, t - 1],
        last_outdoor_c=series.outdoor_c[g, t - 1],
        peak_kw=state.peak_kw.copy(),
        peak_price=bank.peak_price[g],
        peak_floor_kw=bank.peak_floor_kw[g],
        peak_share=bank.peak_share[g],
        period_rows_left=series.period_rows_left[g, t],
        batteries=BatteryView(
            stored_kwh=state.battery_kwh.copy(),
            floor_kwh=(1.0 - batteries.usable_fraction) * batteries.capacity_kwh[g],
            full_kwh=state.battery_full_kwh.copy(),
            power_kw=batteries.power_kw[g],
            efficiency=interpolate(batteries.efficiency_curve, 1.0) * batteries.efficiency_scale[g],
            wear_price=batteries.wear_price[g],
        ),
        devices=DeviceView(
            plugged=devices.plugged[g, t],
            stored_kwh=state.device_kwh.copy(),
            target_kwh=devices.target_kwh[g, t],
            capacity_kwh=devices.capacity_kwh[g],
            rows_left=devices.declared_rows[g, t],
            import_kw=devices.import_kw[g],
            export_kw=devices.export_kw[g],
            least_kw=devices.least_kw[g],
            efficiency=devices.efficiency[g],
        ),
        home_import_kw=series.home_import_kw[g, t],
        home_export_kw=series.home_export_kw[g, t],
        community_import_kw=series.community_import_kw[g, t],
        community_export_kw=series.community_export_kw[g, t],
        forecaster=forecaster,
        history=partial(_measured, bank, g, t),
    )


def _measured(bank: ScenarioBank, scenario: Ints, row: Ints, rows: int) -> tuple[Floats, Floats]:
    """Load and sun [N, B, rows] before ``row``. A bank keeps at least a day before every scenario."""
    if (rows > row).any():
        raise ValueError(f"the bank {bank.name!r} does not keep {rows} rows before the one that is decided")
    g, past = scenario[:, None], row[:, None] + np.arange(-rows, 0)
    return np.swapaxes(bank.series.load_kw[g, past], 1, 2), np.swapaxes(bank.series.pv_kw[g, past], 1, 2)
