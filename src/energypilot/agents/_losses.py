"""Formulas that several algorithms share. The network axis S goes first, and a number per network is a tensor [S]."""

import torch
from torch import Tensor


def net_of_costs(gain: Tensor, costs: Tensor, prices: Tensor) -> Tensor:
    """What is left of ``gain`` [S, ...] after paying ``costs`` [S, ..., M] at some ``prices`` [S, M].

    It is divided by one plus the prices. That does not change which action is the best, and the result keeps its size however
    much the prices grow, so the other settings of an algorithm go on meaning the same.
    """
    prices = prices.view(prices.shape[0], *[1] * (costs.dim() - 2), prices.shape[1])
    return (gain - (prices * costs).sum(-1)) / (1 + prices.sum(-1))


def advantages(reward: Tensor, value: Tensor, next_value: Tensor, cut: Tensor, discount: Tensor, kept: Tensor) -> Tensor:
    """How much better than expected each row went, [S, K, E, O], with the surprises of the rows that follow it.

    Generalized advantage estimation, https://arxiv.org/abs/1506.02438. ``kept`` is its lambda: how much of the next surprise
    each row keeps. Nothing goes past a ``cut`` [S, K, E], although ``next_value`` does look at the row that would follow.
    """
    surprise = reward + discount.view(-1, 1, 1, 1) * next_value - value
    share = ((discount * kept).view(-1, 1, 1) * (1 - cut))[..., None]
    rows = [surprise[:, -1]]
    for row in range(reward.shape[1] - 2, -1, -1):
        rows.append(surprise[:, row] + share[:, row] * rows[-1])
    return torch.stack(rows[::-1], 1)


def expectile_error(surplus: Tensor, expectile: Tensor) -> Tensor:
    """Squared error [S, B] that weighs ``expectile`` when the value was too low and the rest when it was too high.

    With 0.5 the best value is the mean. The closer to 1, the closer to the largest one.
    """
    level = expectile.view(-1, 1)
    return torch.where(surplus > 0, level, 1 - level) * surplus.square()
