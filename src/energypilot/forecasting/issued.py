"""The sun that a weather service forecast the day before, and the demand of ``history``."""

from dataclasses import replace

import numpy as np

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Forecaster, Outlook
from energypilot.contracts.scenario import ScenarioBank
from energypilot.forecasting._seen import same_hour
from energypilot.forecasting.history import History
from energypilot.registry import Component, Settings


class Issued:
    causal = True

    def __init__(self, bank: ScenarioBank) -> None:
        self._bank = bank
        self._history = History(bank)

    def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
        # What the bank keeps for an hour came out a day before it, so nobody has yet what comes after 24 hours.
        issued = same_hour(self._bank, row, horizon, before=row + round(24 / self._bank.step_hours))
        sun = self._bank.series.pv_issued_kw[scenario[:, None], issued]
        return replace(self._history.outlook(scenario, row, horizon), pv_kw=np.swapaxes(sun, 1, 2))


COMPONENT = Component("issued", Settings, lambda _: Issued)
_contract: type[Forecaster] = Issued
