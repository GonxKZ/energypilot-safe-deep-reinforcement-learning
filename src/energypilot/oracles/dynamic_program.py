"""The least that can be paid with a battery alone, on the exact physics: dynamic programming over a grid of energies."""

from typing import Annotated

import numpy as np
from pydantic import Field

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Oracle, Plan
from energypilot.contracts.scenario import ScenarioBank
from energypilot.registry import Component, Settings


class DynamicProgramSettings(Settings):
    energies: Annotated[int, Field(ge=3)] = 129  # from empty to full
    powers: Annotated[int, Field(ge=3)] = 81  # from discharging to charging, both at full power


class DynamicProgram:
    """Homes without devices, limits or a charge for the peak do not affect each other, so each battery is solved alone."""

    name = "dynamic-program"

    def __init__(self, settings: DynamicProgramSettings) -> None:
        self._settings = settings

    def solve(self, bank: ScenarioBank) -> Plan:
        # Numba takes a while to load, and `energypilot --help` does not need it.
        from energypilot.oracles._recursion import cheapest
        from energypilot.simulation.kernel import BatteryModel

        _refuse_what_ties_the_rows(bank)
        fleet, series, hours = bank.batteries, bank.series, bank.step_hours
        kept = (1.0 - fleet.self_discharge_per_hour) ** hours
        curves = [np.ascontiguousarray(part) for part in (fleet.efficiency_curve, fleet.charge_curve, fleet.discharge_curve)]
        shape = (*series.load_kw.shape, 1 + len(bank.devices.kind))
        power, stored, objective = np.zeros(shape), np.zeros(shape), np.zeros(len(bank.ids))
        for g, b in np.ndindex(*fleet.capacity_kwh.shape):
            rows = slice(bank.first_row[g], bank.last_row[g])
            buy, sell = series.buy[g, rows], series.sell[g, rows]
            demand = series.load_kw[g, rows, b] - series.pv_kw[g, rows, b]
            facts: Floats = np.stack(np.broadcast_arrays(hours, demand, buy, sell, fleet.wear_price[g, b]), -1)
            battery = BatteryModel(
                float(fleet.capacity_kwh[g, b]),
                float(fleet.power_kw[g, b]),
                float(fleet.efficiency_scale[g, b]),
                fleet.usable_fraction,
                fleet.capacity_loss,
                *curves,
            )
            worth, start = float(buy.mean()), float(fleet.start_kwh[g, b])
            power[g, rows, b, 0], stored[g, rows, b, 0], cost = cheapest(
                battery, start, kept, facts, worth, self._settings.energies, self._settings.powers
            )
            objective[g] += cost + worth * start
        return Plan(power_kw=power, stored_kwh=stored, objective=objective)


def _refuse_what_ties_the_rows(bank: ScenarioBank) -> None:
    """The grid only remembers the energy of one battery. Anything else that ties rows or homes together does not fit."""
    series = bank.series
    inside = [slice(first, last) for first, last in zip(bank.first_row, bank.last_row, strict=True)]
    limits = (series.home_import_kw, series.home_export_kw, series.community_import_kw, series.community_export_kw)
    found = {
        "devices": any(bank.devices.plugged[g, rows].any() for g, rows in enumerate(inside)),
        "limits": any(np.isfinite(limit[g, rows]).any() for limit in limits for g, rows in enumerate(inside)),
        "a price for the peak": bool(bank.peak_price.any()),
    }
    if any(found.values()):
        what = " and ".join(name for name, there in found.items() if there)
        raise ValueError(f"dynamic-program only solves a battery that is alone, and {bank.name!r} has {what}: use window-lp")


COMPONENT = Component("dynamic-program", DynamicProgramSettings, DynamicProgram)
_contract: type[Oracle] = DynamicProgram
