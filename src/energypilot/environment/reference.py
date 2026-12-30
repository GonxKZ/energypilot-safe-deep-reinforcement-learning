"""What the usual rule does in every scenario: how much money is at stake, and where the windows of a learner begin."""

from dataclasses import dataclass
from typing import Self

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Forecaster
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.controllers.self_consumption import SelfConsumption, SelfConsumptionSettings
from energypilot.outcomes.bill import bill
from energypilot.safety.boxes import Boxes
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes


def play_reference(bank: ScenarioBank, forecaster: Forecaster) -> StepRecord:
    """Every scenario with the battery following the meter, and the devices charging flat out from the moment they come."""
    rule = SelfConsumption(SelfConsumptionSettings(charge="flat-out"))
    return run_episodes(BatchSimulator(bank, forecaster, len(bank.ids)), rule, Boxes())


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Reference:
    scale: Floats  # [G] money a home pays in an hour, never under a tenth of the median of the bank
    peak_kw: Floats  # [G, R, B] of the billing period so far, when each row of the scenario begins

    @classmethod
    def of(cls, trace: StepRecord, bank: ScenarioBank) -> Self:
        """From what ``play_reference`` played.

        The rewards of a scenario are divided by its scale, so that a dear tariff does not weigh more than a cheap one.
        Without a least value, those of a home that hardly pays anything would be enormous.
        """
        hours = (bank.last_row - bank.first_row) * bank.step_hours
        money = bill(trace, bank).mean(-1) / hours
        least = float(np.median(np.abs(money))) / 10 or 1.0  # one, where nobody pays anything
        return cls(scale=np.maximum(money, least), peak_kw=np.swapaxes(trace.flows.peak_before_kw, 0, 1))
