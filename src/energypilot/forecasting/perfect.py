"""What will really happen. It serves to measure how much a forecast is worth, never to compete."""

import numpy as np

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Forecaster, Outlook
from energypilot.contracts.scenario import ScenarioBank
from energypilot.forecasting._seen import same_hour
from energypilot.registry import Component, Settings


class Perfect:
    causal = False

    def __init__(self, bank: ScenarioBank) -> None:
        self._bank = bank

    def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
        x, v, end = self._bank.series, self._bank.devices, np.full(row.shape, self._bank.series.buy.shape[1])
        at = scenario[:, None], same_hour(self._bank, row, horizon, before=end)
        # The last day is repeated without its cars: a stay cut in half would have no arrival or no departure.
        real = row[:, None] + np.arange(horizon) < end[:, None]
        here = v.plugged[at] & real[..., None, None]
        arrival = np.where(here, v.arrival_kwh[at], np.nan)
        arrival[:, 0] = np.nan  # that device is already in the view
        return Outlook(
            load_kw=np.swapaxes(x.load_kw[at], 1, 2),
            pv_kw=np.swapaxes(x.pv_kw[at], 1, 2),
            buy=x.buy[at],
            sell=x.sell[at],
            co2_kg=x.co2_kg[at],
            plugged=np.moveaxis(here, 1, -1),
            arrival_kwh=np.moveaxis(arrival, 1, -1),
            target_kwh=np.moveaxis(np.where(here, v.target_kwh[at], 0.0), 1, -1),
            departs=np.moveaxis(here & v.departs[at], 1, -1),
        )


COMPONENT = Component("perfect", Settings, lambda _: Perfect)
_contract: type[Forecaster] = Perfect
