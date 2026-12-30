"""Three rows that can be worked out with pencil and paper, and policies whose density is known.

The state is 0 or 1 and both starts are as likely. "Up" leads to 1 three times out of four, and "down" one out of four. Being
in 1 pays 3 and going up costs 2. The first budget counts the times it went up; the second, the rows spent in 1.

The record goes up half of the time: 1.5 rows in 1 and 1.5 times up in three rows, so it obtains 1.5. ``EAGER`` goes up nine
times out of ten from 0 and half of the times from 1. It is in 1 with probability 0.5, 0.6 and 0.58, and goes up with 0.7,
0.66 and 0.668: 1.68 rows in 1 and 2.028 times up, so it obtains 3 x 1.68 - 2 x 2.028 = 0.984.
"""

from collections.abc import Callable
from dataclasses import fields
from itertools import product
from math import log, pi
from typing import Any

import torch
from torch import Generator, Tensor

from energypilot.contracts.learning import Policy, Trajectories

EAGER = (0.9, 0.5)
VALUE, UPS, ROWS_IN_ONE = 0.984, 2.028, 1.68


class Choices:
    """Goes up (1) or down (-1). ``up`` is the probability of the first from each state, one pair per network."""

    def __init__(self, *up: tuple[float, float]) -> None:
        self._up = torch.tensor(up, dtype=torch.float64)

    def _of(self, obs: Tensor) -> Tensor:
        if len(obs) != len(self._up):  # what a real ensemble does with a tensor of another number of networks
            raise RuntimeError(f"expected {len(self._up)} networks and got {len(obs)}")
        return self._up.to(obs.device).gather(1, (obs[..., 0] > 0).long())

    def mean(self, obs: Tensor) -> Tensor:
        return (2 * self._of(obs) - 1)[..., None]

    def sample(self, obs: Tensor, active: Tensor, generator: Generator | None = None) -> tuple[Tensor, Tensor]:
        up = self._of(obs)
        action = (2.0 * (torch.rand(up.shape, dtype=up.dtype, device=up.device, generator=generator) < up) - 1)[..., None]
        return action, self.log_prob(obs, action, active)

    def log_prob(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        up = self._of(obs)
        return torch.where(action[..., 0] > 0, up, 1 - up).log() * active[..., 0]


class Normal:
    """Proposes ``center`` with a normal noise of ``sigma``, whatever it sees."""

    def __init__(self, center: tuple[float, ...], sigma: float) -> None:
        self._center, self._sigma = torch.tensor(center), sigma

    def mean(self, obs: Tensor) -> Tensor:
        return self._center.expand(*obs.shape[:-1], -1)

    def sample(self, obs: Tensor, active: Tensor, generator: Generator | None = None) -> tuple[Tensor, Tensor]:
        action = self._center + self._sigma * torch.randn(active.shape, generator=generator)
        return action, self.log_prob(obs, action, active)

    def log_prob(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        distance = (action - self._center) / self._sigma
        return ((-0.5 * distance**2 - log(self._sigma) - 0.5 * log(2 * pi)) * active).sum(-1)


def noise(n: int, rows: int, sigma: float, *, active: Tensor) -> Trajectories:
    """A record that proposes zero with a normal noise in the numbers that ``active`` [A] says. Every row costs one."""
    obs, everywhere = torch.zeros(n, rows + 1, 1), active.expand(n, rows + 1, -1)
    still = Normal((0.0,) * active.shape[-1], sigma)
    action, log_mu = still.sample(obs[:, 1:], everywhere[:, 1:], Generator().manual_seed(n))
    return Trajectories(
        obs=obs,
        action=action,
        active=everywhere,
        reward=-torch.ones(n, rows),
        cost=torch.zeros(n, rows, 0),
        log_mu=log_mu,
        week=torch.arange(n) % 5,
    )


def walk(start: Tensor, up: Tensor, die: Tensor, week: Tensor) -> Trajectories:
    """The windows that follow from every ``start`` [n], decision [n, 3] and throw of a die of four faces [n, 3]."""
    state = torch.cat([start[:, None], (die < torch.where(up, 3, 1)).long()], 1)  # where it leads does not depend on where it is
    now = state[:, :3].double()
    return Trajectories(
        obs=(2.0 * state - 1)[..., None],
        action=(2.0 * up - 1)[..., None],
        active=torch.ones(len(start), 4, 1),
        reward=3 * now - 2 * up.double(),
        cost=torch.stack([up.double(), now], -1),
        log_mu=torch.full((len(start), 3), log(0.5), dtype=torch.float64),
        week=week,
    )


def every_window() -> Trajectories:
    """The 1,024 equally likely windows once each: over them, what is unbiased is exact."""
    faces = [(0, 1), *[(False, True), range(4)] * 3]
    drawn = torch.tensor(list(product(*faces)))
    return walk(drawn[:, 0], drawn[:, 1::2] > 0, drawn[:, 2::2], torch.arange(len(drawn)) % 4)


def without_the_second_step_up() -> Trajectories:
    """Those of ``every_window`` that go down in the second row: nobody who always goes up is followed any further."""
    data = every_window()
    some = data.action[:, 1, 0] < 0
    return Trajectories(**{field.name: getattr(data, field.name)[some] for field in fields(data)})


def some_windows(generator: Generator, weeks: int, each: int) -> Trajectories:
    n = weeks * each
    return walk(
        torch.randint(2, (n,), generator=generator),
        torch.rand(n, 3, generator=generator) < 0.5,
        torch.randint(4, (n, 3), generator=generator),
        torch.arange(weeks).repeat_interleave(each),
    )


def true_value(of: Callable[[float, float], float], policy: tuple[float, float] = EAGER) -> tuple[Tensor, Tensor]:
    """Q [3, state, up] and V [3, state] of a policy, the last row first, for something counted as ``of(state, up)``."""
    q, v = torch.zeros(3, 2, 2, dtype=torch.float64), torch.zeros(4, 2, dtype=torch.float64)
    for left in range(3):
        for state in (0, 1):
            for up in (0, 1):
                likely = 0.75 if up else 0.25
                q[left, state, up] = of(state, up) + likely * v[left, 1] + (1 - likely) * v[left, 0]
            v[left + 1, state] = policy[state] * q[left, state, 1] + (1 - policy[state]) * q[left, state, 0]
    return q, v[1:]


def along(data: Trajectories, q: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """The value of what was recorded in every row, [n, 3]."""
    state, up, left = (data.obs[:, :3, 0] > 0).long(), (data.action[..., 0] > 0).long(), torch.tensor([2, 1, 0])
    return q[left, state, up], v[left, state]


def listed(tensor: Tensor) -> list[Any]:
    """PyTorch does not say what is in the list that it gives."""
    values: list[Any] = tensor.tolist()  # pyright: ignore[reportUnknownMemberType]
    return values


_policies: tuple[type[Policy], ...] = (Choices, Normal)
