"""Behavior cloning: it does what the record shows, without looking at the reward.

With prices, an example counts exp(-price · cost) times. Among all the policies, the one that is learned then makes the sum of
its distance to the record, as a KL divergence, and the price of its own costs as small as possible.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Literal, cast

from pydantic import PositiveInt

from energypilot.agents._learner import BaseLearner
from energypilot.agents._settings import Positive
from energypilot.registry import Component, Settings

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor, device

    from energypilot.contracts.learning import Batch, LearnerFactory, LearnerShape, OffPolicyLearner
    from energypilot.networks.ensemble import EnsembleLinear


class CloningSettings(Settings):
    # "truncated" is the policy of IQL and learns how sure the record is. "tanh" is the one of SAC, which can go on from it: it
    # only learns the mean, because at the ends of the box, where an expert often is, it has no density.
    head: Literal["truncated", "tanh"] = "truncated"
    hidden: tuple[PositiveInt, ...] = (256, 256)
    learning_rate: Positive = 3e-4
    deviation: Positive = 1.0  # at the start. With "tanh", before the tangent and for good


class Cloning(BaseLearner):
    def __init__(self, settings: CloningSettings, shape: LearnerShape, seeds: Sequence[int], where: device) -> None:
        super().__init__(shape, seeds, where)
        import torch

        from energypilot.networks.ensemble import ensemble_mlp
        from energypilot.networks.heads import SquashedNormal, TruncatedNormal

        rate, deviation = self._each(settings, "learning_rate", "deviation")
        self._squashed = settings.head == "tanh"
        if self._squashed:
            net = ensemble_mlp([shape.features, *settings.hidden, 2 * shape.actions], self._weights)
            last = cast("EnsembleLinear", net[-1])
            with torch.no_grad():  # the squared error does not move this half, and the layers before it cannot do it either
                last.weight[..., shape.actions :] = 0.0
                last.bias[..., shape.actions :] = deviation.log().view(-1, 1, 1)
            self.policy = SquashedNormal(net)
        else:
            net = ensemble_mlp([shape.features, *settings.hidden, shape.actions], self._weights)
            self.policy = TruncatedNormal(net, shape.actions, deviation)
        self._adam = self._teach({"policy": self.policy}, rate)

    def update(self, batch: Batch) -> Mapping[str, Tensor]:
        price = (self._prices[:, None] * batch.cost).sum(-1)
        weight = (price.amin(1, keepdim=True) - price).exp()  # against the cheapest example, so that they never are all zero
        if self._squashed:
            error = ((self.policy.mean(batch.obs) - batch.action).square() * batch.active).sum(-1)
        else:
            error = -self.policy.log_prob(batch.obs, batch.action, batch.active)
        loss = (weight * error).mean(-1)
        self._adam.descend(loss.sum())
        return {"loss": loss.detach()}


def _build(settings: CloningSettings) -> LearnerFactory:
    return partial(Cloning, settings)


COMPONENT = Component("cloning", CloningSettings, _build)

if TYPE_CHECKING:
    _contract: type[OffPolicyLearner] = Cloning
