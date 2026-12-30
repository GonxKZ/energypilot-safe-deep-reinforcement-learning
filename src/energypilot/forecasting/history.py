"""Tomorrow will be like the last days: hour by hour, a part of the last one and a part of the mean of up to seven.

When a scenario begins there is only one day to look at. The mean never looks for more in the days of another split.
"""

import numpy as np

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Forecaster, Outlook
from energypilot.contracts.scenario import ScenarioBank
from energypilot.forecasting._seen import public_outlook, same_hour, seen
from energypilot.registry import Component, Settings

DAYS = 7
LAST_DAY_OF_LOAD, LAST_DAY_OF_SUN = 0.3, 0.5  # how much the last day counts; the mean, which has it too, counts the rest


class History:
    causal = True

    def __init__(self, bank: ScenarioBank) -> None:
        self._bank = bank
        load_kw, pv_kw = seen(bank)
        day = round(24 / bank.step_hours)
        self._load_kw = _mixed(load_kw, LAST_DAY_OF_LOAD, day)
        self._pv_kw = _mixed(pv_kw, LAST_DAY_OF_SUN, day)

    def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
        g, past = scenario[:, None], same_hour(self._bank, row, horizon, before=row)
        return public_outlook(
            self._bank,
            scenario,
            row,
            load_kw=np.swapaxes(self._load_kw[g, past], 1, 2),
            pv_kw=np.swapaxes(self._pv_kw[g, past], 1, 2),
        )


def _mixed(measured: Floats, last_day: float, day: int) -> Floats:
    """What each row says about its hour of the days to come, [G, T, B]. It only knows that row and the ones before."""
    rows: int = measured.shape[1]
    total, days = np.zeros_like(measured), np.zeros((rows, 1))
    for back in range(0, min(DAYS * day, rows), day):
        total[:, back:] += measured[:, : rows - back]
        days[back:] += 1
    return last_day * measured + (1 - last_day) * total / days


COMPONENT = Component("history", Settings, lambda _: History)
_contract: type[Forecaster] = History
