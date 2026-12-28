"""Tomorrow will be like yesterday: the load and the sun of the same hour of the last day that was measured."""

import numpy as np

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Forecaster, Outlook
from energypilot.contracts.scenario import ScenarioBank
from energypilot.forecasting._seen import public_outlook, same_hour, seen
from energypilot.registry import Component, Settings


class Persistence:
    causal = True

    def __init__(self, bank: ScenarioBank) -> None:
        self._bank = bank
        self._load_kw, self._pv_kw = seen(bank)

    def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
        g, past = scenario[:, None], same_hour(self._bank, row, horizon, before=row)
        return public_outlook(
            self._bank,
            scenario,
            row,
            load_kw=np.swapaxes(self._load_kw[g, past], 1, 2),
            pv_kw=np.swapaxes(self._pv_kw[g, past], 1, 2),
        )


COMPONENT = Component("persistence", Settings, lambda _: Persistence)
_contract: type[Forecaster] = Persistence
