"""The critics of the algorithms that learn from any transition."""

from collections.abc import Sequence
from copy import deepcopy
from typing import Self

import torch
from torch import Generator, Tensor, nn

from energypilot.contracts.learning import LearnerShape
from energypilot.networks.ensemble import ensemble_mlp


class Critics(nn.Module):
    """What each network expects after a proposal: first the reward and then each of the ``costs``.

    Every network has ``count`` critics that start from other weights. The costs have networks of their own, because in a shared
    one they would change what is learned about the reward even when their price is zero. A number without effect enters as a
    zero, so nothing depends on it.
    """

    def __init__(
        self,
        shape: LearnerShape,
        costs: int,
        count: int,
        hidden: Sequence[int],
        generators: Sequence[Generator],
        *,
        layer_norm: bool,
    ) -> None:
        super().__init__()
        self.count = count
        each = [generator for generator in generators for _ in range(count)]
        inputs = shape.features + shape.actions
        self.nets = nn.ModuleDict({"reward": ensemble_mlp([inputs, *hidden, 1], each, layer_norm=layer_norm)})
        if costs:
            self.nets["cost"] = ensemble_mlp([inputs, *hidden, costs], each, layer_norm=layer_norm)

    def forward(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        """[S, count, B, 1 + costs]"""
        return torch.cat(self.apart(obs, action, active), -1)

    def apart(self, obs: Tensor, action: Tensor, active: Tensor) -> list[Tensor]:
        """The reward and, if there are any, the costs, each in a tensor [S, count, B, ...] of its own.

        PyTorch adds the numbers of a column of a larger tensor in another order. A critic that learns from here changes the
        same with costs and without them, up to the last digit.
        """
        seen = torch.cat([obs, action * active], -1).repeat_interleave(self.count, 0)
        said = [net(seen) for net in self.nets.values()]
        return [value.view(-1, self.count, *value.shape[1:]) for value in said]

    def worst(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        """[S, B, 1 + costs]: the lowest reward and the highest costs that any critic of the network expects.

        An overestimated reward attracts the policy, and an underestimated cost lets it break a budget.
        """
        values = self(obs, action, active)
        return torch.cat([values[..., :1].amin(1), values[..., 1:].amax(1)], -1)

    def target(self) -> Self:
        """A copy that no optimizer touches and that only moves with ``follow``."""
        return deepcopy(self).requires_grad_(False)

    @torch.no_grad()
    def follow(self, other: Self, rate: Tensor) -> None:
        """Take a step towards ``other``. With a ``rate`` [S] of 1 both are the same, which is having no targets."""
        part = rate.repeat_interleave(self.count).view(-1, 1, 1)
        for slow, fast in zip(self.parameters(), other.parameters(), strict=True):
            slow.lerp_(fast, part)


def bellman_error(values: Tensor, target: Tensor) -> Tensor:
    """Squared error [S] of ``values`` [S, count, B, O] against ``target`` [S, B, O], added over the critics and outputs."""
    return (values - target[:, None]).square().mean(2).sum((1, 2))
