"""What whole scenarios cost, to compare one control with another."""

from dataclasses import dataclass

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.outcomes.reward import paid, worn_kwh


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BillTerms:
    """Money each home pays for its scenario, [N, B]."""

    energy: Floats  # bought less sold, and less what the battery keeps
    wear: Floats  # of the batteries
    peak: Floats  # of every billing period

    def total(self) -> Floats:
        return self.energy + self.wear + self.peak


def bill_terms(trace: StepRecord, bank: ScenarioBank) -> BillTerms:
    """What the battery holds at the end counts at the mean price of a kWh, so that emptying it is not a saving.

    The trace has to begin where the bank says.
    """
    f, live = trace.flows, trace.flows.live[..., None]
    g = f.scenario[0]
    closes = f.live & ((bank.series.period_rows_left[g, f.row] == 1) | (f.row == bank.last_row[g] - 1))
    peak_kw = np.maximum(np.maximum(f.peak_before_kw, f.net_kw), bank.peak_floor_kw[g][:, None])
    mean_price = (f.buy * f.live).sum(0) / f.live.sum(0)
    spent_kwh = bank.batteries.start_kwh[g] - f.battery_kwh[-1]
    return BillTerms(
        energy=np.where(live, paid(f, f.net_kw), 0.0).sum(0) + mean_price[:, None] * spent_kwh,
        wear=bank.batteries.wear_price[g] * np.where(live, worn_kwh(f), 0.0).sum(0),
        peak=(bank.peak_price * bank.peak_share)[g][:, None] * np.where(closes[..., None], peak_kw, 0.0).sum(0),
    )


def bill(trace: StepRecord, bank: ScenarioBank) -> Floats:
    """Money each home pays for its scenario, [N, B]."""
    return bill_terms(trace, bank).total()
