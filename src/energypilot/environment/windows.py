"""Many communities learning at once, each one in its own window of the training scenarios."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from pydantic import PositiveInt
from torch import Tensor, device

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.contracts.control import Controller, Forecaster
from energypilot.contracts.outcomes import ConstraintModel, RewardModel
from energypilot.contracts.safety import SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Start
from energypilot.environment.actions import ActionSettings, action_codec
from energypilot.environment.observation import Features, HomeObserver, ObservationSettings, Scales
from energypilot.environment.reference import Reference, play_reference
from energypilot.environment.statistics import fact_table, fit_scales
from energypilot.environment.types import CPU, ActionCodec, Observer, StateBatch, TrainingEnv, Transition
from energypilot.outcomes.budgets import ServiceBudgets
from energypilot.outcomes.reward import MoneyReward, RewardSettings
from energypilot.registry import Choice, Settings
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import play_row


class EnvironmentSettings(Settings):
    """Everything around a policy while it learns. Variants that learn at the same time have an environment each."""

    days: PositiveInt = 7  # of every window
    communities: PositiveInt = 8  # for each network
    observation: ObservationSettings = ObservationSettings()
    action: ActionSettings = ActionSettings()
    reward: RewardSettings = RewardSettings()
    safety: Choice = Choice(name="boxes")
    fallback: Choice | None = None  # the control that a layer with a shield turns to


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Parts:
    """What a proposal goes through. They belong to one environment, because some of them remember."""

    codec: ActionCodec
    safety: SafetyLayer
    fallback: Controller | None = None
    reward: RewardModel = field(default_factory=MoneyReward)
    budgets: ConstraintModel = field(default_factory=ServiceBudgets)


def build_environment(
    settings: EnvironmentSettings,
    bank: ScenarioBank,
    forecaster: Forecaster,
    *,
    seeds: Sequence[int],
    scales: Scales | None = None,
    where: device = CPU,
) -> "WindowEnv":
    """``seeds`` has one number for each network. Without ``scales``, the statistics come from this same bank."""
    codec = action_codec(settings.action, bank.devices.kind)
    features = Features(settings.observation, bank.devices.kind)
    table = fact_table(bank, forecaster, features, where)
    observer = HomeObserver(
        features, scales or fit_scales(bank, forecaster, features, table), codec.units, table=table, where=where
    )
    parts = Parts(
        codec=codec,
        safety=settings.safety.make("energypilot.safety"),
        fallback=settings.fallback.make("energypilot.controllers") if settings.fallback else None,
        reward=MoneyReward(settings.reward),
    )
    return WindowEnv(bank, forecaster, observer, parts, seeds=seeds, communities=settings.communities, days=settings.days)


class WindowEnv:
    """Communities of several networks, side by side: the first ``communities`` belong to the first network, and so on.

    A window is a stretch of one scenario, so it never joins two blocks of the calendar. It begins at any hour, with any
    energy in the batteries and with the peak that the usual rule would have by then. When it ends, the problem does not:
    the learner goes on adding the value of the last state.
    """

    def __init__(
        self,
        bank: ScenarioBank,
        forecaster: Forecaster,
        observer: HomeObserver,
        parts: Parts,
        *,
        seeds: Sequence[int],
        communities: int = 8,
        days: int = 7,
    ) -> None:
        self.bank, self.codec, self.networks = bank, parts.codec, len(seeds)
        self.reference = Reference.of(play_reference(bank, forecaster), bank)
        self._observer, self._parts, self._where = observer, parts, observer.where
        self._communities, self._rows = communities, round(24 * days / bank.step_hours)
        copies = len(seeds) * communities
        self._simulator = BatchSimulator(bank, forecaster, copies)
        self._until = np.zeros(copies, np.int64)  # one past the last row of every window
        self._offered = np.arange(len(bank.ids))
        self._remember = (parts.codec, *((parts.fallback,) if parts.fallback else ()))
        self.begin(seeds)

    @property
    def observer(self) -> Observer:
        return self._observer

    @property
    def state(self) -> StateBatch:
        return self._state

    def begin(self, seeds: Sequence[int] | None = None) -> None:
        """Start every window again. With other ``seeds``, one for each network, the scenarios are other too.

        Every community has its own generator, which only depends on the seed of its network and on its place among those of
        that network. So a network goes through the same scenarios alone or with any others.
        """
        if seeds is not None:
            if len(seeds) != self.networks:
                raise ValueError(f"{len(seeds)} seeds for {self.networks} networks")
            streams = [stream for seed in seeds for stream in np.random.SeedSequence(seed).spawn(self._communities)]
            self._generators = [np.random.default_rng(stream) for stream in streams]
        everyone = np.arange(self._until.size)
        for remembers in self._remember:  # the first time, they have to know how many there are
            remembers.reset(everyone, 0)
        self._start_again(everyone)
        # The first windows are cut at any point, or all the communities would begin the next ones at the same time.
        ahead = self._until - self._simulator.state.row
        self._until -= np.array([rng.integers(rows) for rng, rows in zip(self._generators, ahead, strict=True)])
        self._view = self._simulator.view()
        self._state = StateBatch.of(self._simulator.state, self._where)

    def focus(self, groups: Sequence[str]) -> None:
        offered = np.flatnonzero(np.isin(self.bank.groups, groups))
        unknown = sorted(set(groups) - set(self.bank.groups))
        if unknown or not offered.size:
            raise ValueError(f"the bank has no scenarios of {', '.join(unknown) or 'no group'}: {sorted(set(self.bank.groups))}")
        self._offered = offered

    def step(self, action: Tensor) -> Transition:
        """Play one row. ``action`` [N, B, A] is what the policies propose, and it may be outside [-1, 1]."""
        numbers = action.detach().cpu().numpy().astype(np.float64)
        if not np.isfinite(numbers).all():
            raise ValueError("a policy proposes something that is not a number: what it learned is lost")
        before, view, parts = self._state, self._view, self._parts
        order = parts.codec.decode(numbers, view)
        record = play_row(self._simulator, view, order, parts.safety, fallback=parts.fallback)
        reward = parts.reward.terms(record, self.bank).total() / self.reference.scale[record.flows.scenario][:, None]
        after = self._state = StateBatch.of(self._simulator.state, self._where)
        ended = self._simulator.state.row >= self._until
        if ended.any():
            self._start_again(np.flatnonzero(ended))
            self._state = StateBatch.of(self._simulator.state, self._where)
        self._view = self._simulator.view()
        return Transition(
            before=before,
            action=action,
            active=self._observer.active(before),
            reward=self._tensor(reward),
            cost=self._tensor(parts.budgets.costs(record)),
            after=after,
            cut=self._tensor(ended),
            record=record,
        )

    def _start_again(self, copies: Ints) -> None:
        """Only these communities forget what they were doing."""
        self._place(copies)
        self._parts.safety.reset(copies)
        for n in map(int, copies):
            seed = int(self._generators[n].integers(2**31))
            for remembers in self._remember:
                remembers.reset(np.array([n]), seed)

    def _place(self, copies: Ints) -> None:
        bank, fleet = self.bank, self.bank.batteries
        drawn = [self._draw(self._generators[n]) for n in map(int, copies)]
        g, row = np.array([d[0] for d in drawn]), np.array([d[1] for d in drawn])
        self._until[copies] = row + np.minimum(self._rows, bank.last_row[g] - bank.first_row[g])
        reserve = (1.0 - fleet.usable_fraction) * fleet.capacity_kwh[g]
        battery = reserve + np.stack([d[2] for d in drawn]) * (fleet.capacity_kwh[g] - reserve)
        peak = self.reference.peak_kw[g, row - bank.first_row[g]]
        self._simulator.place(copies, Start(scenario=g, row=row, battery_kwh=battery, peak_kw=peak))

    def _draw(self, rng: np.random.Generator) -> tuple[int, int, Floats]:
        """A scenario, the row where its window begins and how full its batteries are, from 0 to 1."""
        g = int(rng.choice(self._offered))
        first, last = int(self.bank.first_row[g]), int(self.bank.last_row[g])
        row = int(rng.integers(first, max(last - self._rows, first) + 1))
        return g, row, rng.random(int(self.bank.batteries.capacity_kwh.shape[1]))

    def _tensor(self, values: Floats | Bools) -> Tensor:
        return torch.tensor(values, dtype=torch.float32, device=self._where)


_contract: type[TrainingEnv] = WindowEnv
