"""What a safety layer has to fulfil, whatever it is asked for."""

from dataclasses import replace

import numpy as np

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.contracts.control import Order, View
from energypilot.contracts.safety import Alarm, Ruling, SafetyCase, SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.controllers.idle import Idle
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import with_series
from tests.contracts.check_controls import check_restarts
from tests.contracts.compare import assert_same
from tests.contracts.pieces import community, rule, simulate

MILLIWATT = 1e-6  # in kW


class Wild:
    """Orders that no sane control gives: infinite, contradictory or not even numbers."""

    name = "wild"
    causal = True

    def reset(self, copies: Ints, seed: int) -> None:
        self._generator = np.random.default_rng(seed)

    def act(self, view: View) -> Order:
        homes = view.batteries.stored_kwh.shape
        return Order(
            battery_low_kw=self._any_power(homes),
            battery_high_kw=self._any_power(homes),
            device_kw=self._any_power(view.devices.plugged.shape),
            trusted=self._generator.random(view.row.size) < 0.8,
        )

    def _any_power(self, shape: tuple[int, ...]) -> Floats:
        strange: Floats = self._generator.choice(np.array([np.nan, np.inf, -np.inf, 1e9, 0.7]), shape)
        return np.where(self._generator.random(shape) < 0.5, strange, self._generator.uniform(-9, 9, shape))


class Swing(Idle):
    """Fills and empties the battery at full power, an hour each. Between the two they exceed every limit."""

    name = "swing"

    def act(self, view: View) -> Order:
        power = np.where(view.hour_of_day[:, None] % 2 < 1, 1.0, -1.0) * view.batteries.power_kw
        return replace(super().act(view), battery_low_kw=power, battery_high_kw=power)


class Inspector:
    """Stands in front of a safety layer and looks at every ruling."""

    def __init__(self, layer: SafetyLayer) -> None:
        self._layer = layer
        self.needs_fallback = layer.needs_fallback

    @property
    def alarms(self) -> tuple[Alarm, ...]:
        return tuple(self._layer.alarms)

    def reset(self, copies: Ints) -> None:
        self._layer.reset(copies)

    def observe(self, record: StepRecord) -> None:
        self._layer.observe(record)

    def rule(self, case: SafetyCase) -> Ruling:
        ruling, limits, asked = self._layer.rule(case), case.limits, case.requested_kw
        power = ruling.power_kw
        assert power.shape == asked.shape, f"power_kw has the shape {power.shape}, not {asked.shape}"
        assert np.isfinite(power).all(), "a power that is not finite reaches the equipment"
        assert (power <= limits.unit_high_kw + MILLIWATT).all(), "a unit is told to take more than it can"
        assert (power >= limits.unit_low_kw - MILLIWATT).all(), "a unit is told to give more than it can"
        distance = np.sqrt(((power - asked) ** 2).sum((1, 2)))
        assert_same(ruling.distance_kw, distance, "distance_kw is not the distance to the request")
        assert case.fallback_kw is not None or not ruling.replaced.any(), "a fallback that nobody gave has decided"
        assert (ruling.residual_kw >= 0).all(), "residual_kw is negative"
        exceeded = _excess_kw(power, case) > MILLIWATT
        assert (ruling.residual_kw[exceeded] > 0).all(), "a limit is exceeded and residual_kw does not tell"
        fits = _fits(asked, case) & ~ruling.replaced
        assert_same(power, asked, "a request that fits everywhere is changed", where=fits)
        return ruling


def _excess_kw(power: Floats, case: SafetyCase) -> Floats:
    """Largest excess over a limit of the connection, [N]."""
    limits, home = case.limits, power.sum(-1)
    of_homes = np.maximum(home - limits.home_high_kw, limits.home_low_kw - home).max(-1)
    of_community = np.maximum(home.sum(-1) - limits.community_high_kw, limits.community_low_kw - home.sum(-1))
    return np.maximum(of_homes, of_community)


def _fits(asked: Floats, case: SafetyCase) -> Bools:
    limits = case.limits
    possible = ((asked >= limits.unit_low_kw) & (asked <= limits.unit_high_kw)).all((1, 2))
    in_time = (asked[..., 1:] >= limits.deadline_low_kw).all((1, 2))
    return possible & in_time & (_excess_kw(asked, case) <= 0)


def narrow_community() -> ScenarioBank:
    """The invented community with limits so low, both ways, that a control as rough as ``Swing`` almost always exceeds one."""
    bank = community(home_import_kw=3.0, community_import_kw=5.0)
    return with_series(bank, home_export_kw=2.0, community_export_kw=3.0)


def check_layer(layer: SafetyLayer, bank: ScenarioBank | None = None) -> None:
    bank = bank or narrow_community()
    inspected, spare = Inspector(layer), rule("idle") if layer.needs_fallback else None
    check_restarts(Swing(), inspected, bank=bank)  # first, while the layer has nothing to remember
    for asks in (Wild(), Swing(), rule("self-consumption")):
        run_episodes(simulate(bank), asks, inspected, fallback=spare)
