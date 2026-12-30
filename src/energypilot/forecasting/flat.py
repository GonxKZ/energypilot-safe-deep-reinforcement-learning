"""No forecast: the last thing that was measured, repeated. The prices and the stays that are public need none."""

from dataclasses import replace

import numpy as np

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Forecaster, Outlook
from energypilot.contracts.scenario import ScenarioBank
from energypilot.forecasting._seen import public_outlook, seen
from energypilot.registry import Component, Settings


class Flat:
    causal = True

    def __init__(self, bank: ScenarioBank) -> None:
        self._bank = bank
        self._load_kw, self._pv_kw = seen(bank)

    def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
        def repeated(measured: Floats) -> Floats:
            return np.repeat(measured[scenario, row - 1][..., None], horizon, axis=-1)

        load_kw, pv_kw = repeated(self._load_kw), repeated(self._pv_kw)
        public = public_outlook(self._bank, scenario, row, load_kw=load_kw, pv_kw=pv_kw)
        return replace(public, co2_kg=repeated(self._bank.series.co2_kg))


COMPONENT = Component("flat", Settings, lambda _: Flat)
_contract: type[Forecaster] = Flat
