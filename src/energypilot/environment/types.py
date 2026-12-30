"""What a learner and the environment give each other. Its tensors live where the networks are; orders and views, in numpy."""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Protocol

import torch
from torch import Tensor, device

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Order, View
from energypilot.contracts.simulation import CommunityState, StepRecord

CPU = device("cpu")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StateBatch:
    """What has to be stored to rebuild the observation of any set of communities. ``...`` is any leading shape."""

    scenario: Tensor  # [...] integer
    row: Tensor  # [...] integer
    battery_kwh: Tensor  # [..., B]
    battery_full_kwh: Tensor  # [..., B]
    device_kwh: Tensor  # [..., B, D]
    net_kw: Tensor  # [..., B] of the previous row
    peak_kw: Tensor  # [..., B]

    @classmethod
    def of(cls, state: CommunityState, where: device = CPU) -> "StateBatch":
        """A copy with single precision, because the simulator goes on in its own arrays."""

        def tensor(name: str) -> Tensor:
            kind = torch.int64 if name in ("scenario", "row") else torch.float32
            return torch.tensor(getattr(state, name), dtype=kind, device=where)

        return cls(**{field.name: tensor(field.name) for field in fields(cls)})

    def __getitem__(self, which: Tensor | slice | int) -> "StateBatch":
        """The states that ``which`` picks along the first axis."""
        return StateBatch(**{field.name: getattr(self, field.name)[which] for field in fields(self)})


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Transition:
    before: StateBatch  # [N]
    action: Tensor  # [N, B, A] as it was proposed, even outside [-1, 1]
    active: Tensor  # [N, B, A]
    reward: Tensor  # [N, B] divided by the scale of the scenario
    cost: Tensor  # [N, B, M] in kWh
    after: StateBatch  # [N] before any restart
    cut: Tensor  # [N] 1 where the window ended with this row; the state of the environment is already the next one
    record: StepRecord


class Observer(Protocol):
    """One vector per home, scaled with training statistics.

    ``encode`` reads the exogenous half from a table on the device, to train; ``look`` builds it from the view, to decide.
    Both give the same numbers.
    """

    @property
    def names(self) -> tuple[str, ...]: ...

    def encode(self, state: StateBatch) -> Tensor: ...  # [..., B, F]

    def look(self, view: View) -> Tensor: ...  # [N, B, F]

    def active(self, state: StateBatch) -> Tensor: ...  # [..., B, A]

    def outside(self, obs: Tensor) -> Tensor: ...  # [..., B] share of features beyond what training showed


class ActionCodec(Protocol):
    """How the numbers of a policy become an order, and which numbers would have given an order."""

    @property
    def name(self) -> str: ...

    @property
    def names(self) -> tuple[str, ...]: ...  # [A] what each number is

    @property
    def units(self) -> tuple[int, ...]: ...  # [A] the unit that each number moves: 0 is the battery and 1 + d, device d

    def reset(self, copies: Ints, seed: int) -> None:
        """The given copies begin an episode; the rest go on. Only the forms that listen to a rule have something to forget."""
        ...

    def decode(self, action: Floats, view: View) -> Order:
        """Numbers [N, B, A] to an order. Those outside [-1, 1] count as the nearest end."""
        ...

    def encode(self, order: Order, view: View) -> Floats:
        """The numbers that give this order, or the nearest that this form can say."""
        ...


class TrainingEnv(Protocol):
    """N communities walking through windows of a bank, with their own filter, reward and form of action."""

    @property
    def observer(self) -> Observer: ...

    @property
    def state(self) -> StateBatch: ...

    def step(self, action: Tensor) -> Transition: ...

    def focus(self, groups: Sequence[str]) -> None:
        """From the next window on, draw only scenarios of these groups: the stages of a curriculum."""
        ...
