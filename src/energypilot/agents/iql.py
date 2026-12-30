"""Implicit Q-learning: it learns from a record without ever asking for the value of an action that is not in it.

Kostrikov, Nair and Levine (2021), https://arxiv.org/abs/2110.06169. The order inside a step is the one of their code.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from pydantic import PositiveInt

from energypilot.agents._learner import BaseLearner
from energypilot.agents._settings import CriticSettings, NotNegative, Positive, Share
from energypilot.registry import Component

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor, device

    from energypilot.contracts.learning import Batch, LearnerFactory, LearnerShape, OffPolicyLearner

HEAVIEST = 100.0  # an example counts at most as much as this many


class IqlSettings(CriticSettings):
    expectile: Share = 0.7  # the closer to 1, the closer the value of a home is to the best action of the record
    beta: NotNegative = 3.0  # how much more the good actions count. With 0 it clones the record
    deviation: Positive = 1.0  # of the policy at the start
    decay_steps: PositiveInt | None = 1_000_000  # the rate of the actor falls to zero along these steps, following a cosine


class Iql(BaseLearner):
    def __init__(self, settings: IqlSettings, shape: LearnerShape, seeds: Sequence[int], where: device) -> None:
        super().__init__(shape, seeds, where)
        from energypilot.agents._critics import Critics
        from energypilot.networks.ensemble import ensemble_mlp
        from energypilot.networks.heads import TruncatedNormal

        actor_rate, critic_rate, deviation = self._each(settings, "actor_rate", "critic_rate", "deviation")
        self._discount, self._target_rate, self._scale = self._each(settings, "discount", "target_rate", "reward_scale")
        self._expectile, self._beta = self._each(settings, "expectile", "beta")
        layers = [shape.features, *settings.hidden]
        self.policy = TruncatedNormal(ensemble_mlp([*layers, shape.actions], self._weights), shape.actions, deviation)
        self._actor_adam = self._teach({"policy": self.policy}, actor_rate, decay=settings.decay_steps)
        self.values = ensemble_mlp([*layers, 1], self._weights, layer_norm=settings.layer_norm)
        self._value_adam = self._teach({"values": self.values}, critic_rate)
        self.critics = Critics(shape, 0, settings.critics, settings.hidden, self._weights, layer_norm=settings.layer_norm)
        self._critic_adam = self._teach({"critics": self.critics}, critic_rate.repeat_interleave(settings.critics))
        self._targets = self.critics.target()
        self._keep("targets", self._targets)

    def update(self, batch: Batch) -> Mapping[str, Tensor]:
        import torch

        from energypilot.agents._critics import bellman_error
        from energypilot.agents._losses import expectile_error, net_of_costs

        with torch.no_grad():
            expected = self._targets.worst(batch.obs, batch.action, batch.active)[..., 0]
        value_loss = expectile_error(expected - self.values(batch.obs)[..., 0], self._expectile).mean(-1)
        self._value_adam.descend(value_loss.sum())

        with torch.no_grad():  # both with the value that has just learned
            advantage = expected - self.values(batch.obs)[..., 0]
            weight = (self._beta[:, None] * advantage).exp().clamp(max=HEAVIEST)
            paid = self._scale[:, None] * net_of_costs(batch.reward, batch.cost, self._prices)
            following = self.values(batch.next_obs)[..., 0]
            target = paid + self._discount[:, None] * (1 - batch.terminal) * following
        actor_loss = -(weight * self.policy.log_prob(batch.obs, batch.action, batch.active)).mean(-1)
        self._actor_adam.descend(actor_loss.sum())
        critic_loss = bellman_error(self.critics(batch.obs, batch.action, batch.active), target[..., None])
        self._critic_adam.descend(critic_loss.sum())
        self._targets.follow(self.critics, self._target_rate)
        return {
            "value_loss": value_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "critic_loss": critic_loss.detach(),
            "advantage": advantage.mean(-1),
            "clipped": (weight == HEAVIEST).float().mean(-1),
        }


def _build(settings: IqlSettings) -> LearnerFactory:
    return partial(Iql, settings)


COMPONENT = Component("iql", IqlSettings, _build)

if TYPE_CHECKING:
    _contract: type[OffPolicyLearner] = Iql
