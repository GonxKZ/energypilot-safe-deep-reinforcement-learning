"""The forecast ``issued`` with more or less error than it has. It serves to measure what a better one is worth, never to compete.

With 0 it says what will really happen, like ``perfect``. With 1 it is ``issued``, and with 2 it is wrong by twice as much.
"""

from hashlib import sha256
from typing import Self

import numpy as np
from pydantic import NonNegativeFloat, model_validator

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Forecaster, ForecasterFactory, Outlook
from energypilot.contracts.scenario import ScenarioBank
from energypilot.forecasting.issued import Issued
from energypilot.forecasting.perfect import Perfect
from energypilot.registry import Component, Settings

VARIES = "randomized"  # the group of the scenarios whose conditions vary


class GradedSettings(Settings):
    # How many times the error of ``issued``. With two numbers, each scenario of the group ``randomized`` draws its own
    # between them, and the rest have the usual one.
    error: NonNegativeFloat | tuple[NonNegativeFloat, NonNegativeFloat] = 1.0

    @model_validator(mode="after")
    def _is_an_interval(self) -> Self:
        if isinstance(self.error, tuple) and self.error[0] > self.error[1]:
            raise ValueError("error: the first end of the interval is above the second")
        return self


class Graded:
    causal = False

    def __init__(self, settings: GradedSettings, bank: ScenarioBank) -> None:
        self._perfect, self._issued = Perfect(bank), Issued(bank)
        self._error = _errors(settings, bank)

    def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
        real, told = (one.outlook(scenario, row, horizon) for one in (self._perfect, self._issued))
        times = self._error[scenario]

        def graded(right: Floats, wrong: Floats) -> Floats:
            k = times.reshape(-1, *[1] * (right.ndim - 1))
            least = np.minimum(np.minimum(right, wrong), 0.0)  # an error that is exaggerated does not make a demand negative
            return np.where(right == wrong, right, np.maximum((1 - k) * right + k * wrong, least))

        # ``issued`` says nothing about the cars to come. The energy that they will lack fades until it is the same.
        knows = (times < 1)[:, None, None, None]
        buy = graded(real.buy, told.buy)
        return Outlook(
            load_kw=graded(real.load_kw, told.load_kw),
            pv_kw=graded(real.pv_kw, told.pv_kw),
            buy=buy,
            sell=np.minimum(graded(real.sell, told.sell), buy),
            co2_kg=graded(real.co2_kg, told.co2_kg),
            plugged=np.where(knows, real.plugged, told.plugged),
            arrival_kwh=np.where(knows, graded(real.arrival_kwh, real.target_kwh), np.nan),
            target_kwh=np.where(knows, real.target_kwh, told.target_kwh),
            departs=np.where(knows, real.departs, told.departs),
        )


def _errors(settings: GradedSettings, bank: ScenarioBank) -> Floats:
    """The number of each scenario, [G]. It depends on its name, so it is the same in any bank and for any control."""
    if not isinstance(settings.error, tuple):
        return np.full(len(bank.ids), settings.error)
    low, high = settings.error
    chance = [int.from_bytes(sha256(f"forecast error of {name}".encode()).digest()[:8]) / 2**64 for name in bank.ids]
    varies = np.array([group == VARIES for group in bank.groups])
    return np.where(varies, low + (high - low) * np.array(chance), 1.0)


def build(settings: GradedSettings) -> ForecasterFactory:
    return lambda bank: Graded(settings, bank)


COMPONENT = Component("graded", GradedSettings, build)
_contract: type[Forecaster] = Graded
