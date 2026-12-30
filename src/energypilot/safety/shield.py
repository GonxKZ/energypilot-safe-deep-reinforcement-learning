"""The projection and somebody who watches: when a control stops being trustworthy, a fallback decides in its place.

Whoever decides, what is done has been through the projection. docs/seguridad-de-control.md explains every signal.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from typing import Annotated, Any

import numpy as np
from pydantic import Field, NonNegativeFloat, PositiveFloat

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Order
from energypilot.contracts.safety import Alarm, Ruling, SafetyCase, SafetyLayer
from energypilot.contracts.simulation import StepRecord
from energypilot.outcomes.budgets import Budgets, ServiceBudgets
from energypilot.registry import Component, Settings
from energypilot.safety._alarms import WATT, AlarmLog
from energypilot.safety.projection import distance_kw, late_kw, project

WATT_HOUR = 1e-3  # in kWh
HOURS_OF_A_DAY, HOURS_OF_A_WEEK = 24, 168
TIMES_THE_USUAL = 3  # interventions in a day that deserve a warning
MOST_DRIFT = 0.01  # from what a battery is told to what it does, as a part of its nominal power
MOST_BREACHES = 1000  # the rest are only counted, so that a bad control does not fill the memory


class ShieldSettings(Settings):
    deadline: bool = False  # keep every device above the least power that still gets it ready in time
    most_distance_kw: NonNegativeFloat = 2.0  # from what a community asks for to what fits. Farther, it is replaced
    # What follows is measured in the study. Without a value, nobody watches that signal.
    budgets: Budgets | None = None
    usual_interventions: Annotated[float, Field(ge=0, le=1)] | None = None  # part of the rows in which the projection acts
    most_decision_ms: PositiveFloat | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Breach:
    """A row of a copy that exceeded a limit, with everything that is needed to decide it again."""

    case: SafetyCase
    ruling: Ruling


class Shield:
    needs_fallback = True

    def __init__(self, settings: ShieldSettings) -> None:
        self._settings = settings
        self._log = AlarmLog()
        self._breaches: deque[Breach] = deque(maxlen=MOST_BREACHES)
        self._remember(0)

    def _remember(self, copies: int) -> None:
        self._rows = np.zeros(copies, np.int64)  # since the episode began
        self._interventions = np.zeros(copies)  # of the present day
        self._spent_kwh = np.zeros((copies, len(Budgets.model_fields)))  # by a home, in the present week
        self._overspent = np.zeros(copies, np.bool_)

    @property
    def alarms(self) -> Sequence[Alarm]:
        return self._log.alarms

    @property
    def breaches(self) -> Sequence[Breach]:
        """The last rows that exceeded a limit since the layer was made, also those of episodes that are over."""
        return tuple(self._breaches)

    def reset(self, copies: Ints) -> None:
        self._log.reset(copies)
        if copies.max(initial=-1) >= self._rows.size:  # more copies than ever: all of them begin
            self._remember(int(copies.max()) + 1)
        for memory in (self._rows, self._interventions, self._spent_kwh, self._overspent):
            memory[copies] = 0

    def rule(self, case: SafetyCase) -> Ruling:
        limits, least, spare = case.limits, case.view.devices.least_kw, case.fallback_kw
        power, excess = project(case.requested_kw, limits, deadline=self._settings.deadline, least_kw=least)
        away = distance_kw(power, case.requested_kw)
        distrusted = (_strange(case.order) > 0) | ~case.order.trusted | (away > self._settings.most_distance_kw)
        replaced = (distrusted | self._overspent[: away.size]) & (spare is not None)
        if spare is not None and replaced.any():
            some = np.flatnonzero(replaced)
            power[some], excess[some] = project(
                spare[some], _only(limits, some), deadline=self._settings.deadline, least_kw=least[some]
            )
        self._case, self._away_kw, self._late_kw = case, away, late_kw(power, limits)
        return Ruling(power_kw=power, distance_kw=distance_kw(power, case.requested_kw), residual_kw=excess, replaced=replaced)

    def observe(self, record: StepRecord) -> None:
        settings, order, ruling = self._settings, record.order, record.ruling
        watch = partial(self._log.watch, record.flows)

        for n in np.flatnonzero(watch("residual", "count", ruling.residual_kw, WATT)):
            alone = np.array([n])
            self._breaches.append(Breach(case=_only(self._case, alone), ruling=_only(ruling, alone)))
        if settings.deadline:
            watch("deadline", "count", self._late_kw, WATT)
        watch("order", "fallback", _strange(order), 0)
        watch("observation", "fallback", ~order.trusted, 0)
        watch("distance", "fallback", self._away_kw, settings.most_distance_kw)
        watch("equipment", "warn", self._drift(record), MOST_DRIFT)
        if settings.most_decision_ms is not None:
            watch("decision_ms", "warn", record.decision_ms, settings.most_decision_ms)

        rows = self._rows[: self._away_kw.size]
        rows += 1
        if settings.usual_interventions is not None:
            self._count_interventions(record, settings.usual_interventions, rows)
        if settings.budgets is not None:
            self._compare_with_budgets(record, settings.budgets, rows)

    def _drift(self, record: StepRecord) -> Floats:
        """Largest difference in a home [N] between what its battery was told and what it did, over its nominal power."""
        nominal = self._case.view.batteries.power_kw
        missed = np.abs(record.flows.unit_kw[..., 0] - record.ruling.power_kw[..., 0])
        return np.divide(missed, nominal, out=np.zeros(missed.shape), where=nominal > 0).max(-1)

    def _count_interventions(self, record: StepRecord, usual: float, rows: Ints) -> None:
        day = round(HOURS_OF_A_DAY / record.flows.step_hours)
        count = self._interventions[: rows.size]
        count += self._away_kw > WATT
        self._log.watch(record.flows, "interventions", "warn", count / day, TIMES_THE_USUAL * usual)
        count[rows % day == 0] = 0

    def _compare_with_budgets(self, record: StepRecord, budgets: Budgets, rows: Ints) -> None:
        """Whoever has spent a larger part of a budget than the part of the week that is gone, has gone too fast."""
        week = round(HOURS_OF_A_WEEK / record.flows.step_hours)
        gone = ((rows - 1) % week + 1) / week
        spent, over = self._spent_kwh[: rows.size], self._overspent[: rows.size]
        spent += ServiceBudgets().costs(record).mean(1)
        over[:] = False
        for i, (name, budget) in enumerate(budgets):
            over |= self._log.watch(record.flows, name, "fallback", spent[:, i], budget * gone + WATT_HOUR)
        spent[gone == 1] = 0
        over[gone == 1] = False


def _strange(order: Order) -> Ints:
    """How many powers of each order [N] are not finite."""
    devices = order.device_kw.reshape(order.trusted.size, -1)
    return np.count_nonzero(~np.isfinite(np.concatenate([order.battery_low_kw, order.battery_high_kw, devices], 1)), axis=1)


def _only[Contract](whole: Contract, copies: Ints) -> Contract:
    """The same data with only those copies. The forecaster of a view knows them all, and stays as it is."""
    make: Any = type(whole)
    parts = {field.name: getattr(whole, field.name) for field in fields(make)}
    for name, part in parts.items():
        if isinstance(part, np.ndarray):
            parts[name] = part[copies]
        elif is_dataclass(part) and name != "forecaster":
            parts[name] = _only(part, copies)
    return make(**parts)


COMPONENT = Component("shield", ShieldSettings, Shield)
_contract: type[SafetyLayer] = Shield
