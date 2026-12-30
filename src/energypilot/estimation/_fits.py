"""Fitted Q evaluation: what is still to come after every row, learned from the record.

The value with one row left is what the row gives. With two, what it gives plus the value with one row left of what the policy
would do next, and so on. No value is learned from itself, and every recorded row serves for any number of rows left.

Each of them is a linear regression over some functions of state and action. They can be learned (``_networks``), drawn at random
(``ramps``) or chosen by hand, as in the exam.
"""

from collections.abc import Callable, Sequence
from functools import reduce
from math import sqrt
from typing import cast

import torch
from torch import Generator, Tensor

from energypilot.contracts.learning import Trajectories

type Basis = Callable[[Tensor], Tensor]  # from pairs of state and action [..., F + A] to functions of them [..., d]
type Fit = tuple[Tensor, Tensor]  # Q of what was recorded and V of the policy, both [n, T, 1 + M]


def recorded_pairs(data: Trajectories) -> Tensor:
    """State and action of every row, [n, T, F + A]. A number without effect is zero."""
    return torch.cat([data.obs[:, :-1], data.action * data.active[:, :-1]], -1)


def units(pairs: Tensor) -> tuple[Tensor, Tensor]:
    """Middle and spread of every number. One that hardly moves in the record must not become huge when it does."""
    return pairs.flatten(0, -2).mean(0), pairs.flatten(0, -2).std(0).clamp(min=0.05)


def ramps(pairs: Tensor, functions: int, seed: int) -> Basis:
    """A constant, the ``pairs`` themselves and as many ramps in random directions, all in the units of the record."""
    middle, spread = units(pairs.double())
    random, size = Generator().manual_seed(seed), len(middle)
    slope = 2 * torch.randn(size, functions, generator=random, dtype=torch.float64) / sqrt(size)
    offset = 3 * torch.rand(functions, generator=random, dtype=torch.float64) - 1.5
    slope, offset = slope.to(pairs.device), offset.to(pairs.device)

    def basis(pairs: Tensor) -> Tensor:
        scaled = (pairs.double() - middle) / spread
        return torch.cat([torch.ones_like(scaled[..., :1]), scaled, (scaled @ slope + offset).relu()], -1)

    return basis


def regress(data: Trajectories, proposals: Sequence[Tensor], basis: Basis, *, ridge: float) -> list[Fit]:
    """The regression over ``basis`` for each policy, solved exactly for any number of rows left.

    ``proposals`` has, for each policy, some draws of what it would do in every state, [draws, n, T + 1, A]. The regression is
    about how much each row differs from the mean of the record, so the ``ridge`` pulls towards that mean and not towards zero.
    """
    rows, where = data.reward.shape[1], data.obs.device
    phi, total = basis(recorded_pairs(data)), torch.cat([data.reward[..., None], data.cost], -1).double()
    flat, usual = phi.flatten(0, 1), total.mean((0, 1))
    gram = flat.T @ flat
    gram.diagonal().add_(ridge)
    factor = cast("Tensor", torch.linalg.cholesky(gram))  # pyright: ignore[reportUnknownMemberType]
    now = torch.cholesky_solve(flat.T @ (total - usual).flatten(0, 1), factor).cpu()  # what one row gives
    left = torch.arange(rows, 0, -1, device=where)[:, None]
    found = list[Fit]()
    for proposal in proposals:
        there = reduce(torch.add, (basis(torch.cat([data.obs, action], -1)) for action in proposal)) / len(proposal)
        then = torch.cholesky_solve(flat.T @ there[:, 1:].flatten(0, 1), factor).cpu()  # the functions one row later
        weights = [now]
        for _ in range(1, rows):  # so small that a graphics card would take longer to be told
            weights.append(now + then @ weights[-1])
        weight = torch.stack(weights[::-1]).to(where)  # [T, d, 1 + M]
        q, v = (torch.einsum("ntd,tdm->ntm", at, weight) + left * usual for at in (phi, there[:, :-1]))
        found.append((q, v))
    return found
