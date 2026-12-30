"""Conservative Q-learning: it learns from a record and distrusts the actions that are not in it.

Kumar et al. (2020), https://arxiv.org/abs/2006.04779, with the form of their code: the squared error is not halved, the
targets do not count the entropy and the expected value of all the actions is estimated with samples of three kinds. The
calibrated variant is the one of Nakamoto et al. (2023), https://arxiv.org/abs/2303.05479.
"""

from __future__ import annotations

from functools import partial
from math import log
from typing import TYPE_CHECKING

from pydantic import PositiveInt

from energypilot.agents._settings import NotNegative, Positive
from energypilot.agents._soft import SoftLearner, SoftSettings
from energypilot.registry import Component

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor, device

    from energypilot.contracts.learning import Batch, LearnerFactory, LearnerShape, OffPolicyLearner


class CqlSettings(SoftSettings):
    actor_rate: Positive = 3e-5
    conservatism: NotNegative = 5.0  # how much the values of what is not in the record go down
    sampled_actions: PositiveInt = 4  # of each kind: any action, one of the policy here and one of the policy in the next row
    calibrated: bool = False  # no value goes down below the return that the record shows


class Cql(SoftLearner):
    def __init__(self, settings: CqlSettings, shape: LearnerShape, seeds: Sequence[int], where: device) -> None:
        super().__init__(settings, shape, seeds, where, costs=0)
        [self._conservatism] = self._each(settings, "conservatism")
        self._sampled, self._calibrated = settings.sampled_actions, settings.calibrated

    def update(self, batch: Batch) -> Mapping[str, Tensor]:
        import torch

        from energypilot.agents._critics import bellman_error
        from energypilot.agents._losses import net_of_costs

        now = self._propose(batch)
        with torch.no_grad():
            after, _ = self.policy.act(batch.next_obs, batch.next_active, self._noise.normal(*batch.action.shape[1:]))
            following = self._targets.worst(batch.next_obs, after, batch.next_active)[..., 0]
            paid = self._scale[:, None] * net_of_costs(batch.reward, batch.cost, self._prices)
            target = paid + self._discount[:, None] * (1 - batch.terminal) * following
        values = self.critics(batch.obs, batch.action, batch.active)
        excess = (self._any_value(batch) - values[..., 0]).mean(-1).sum(1)
        critic_loss = bellman_error(values, target[..., None]) + self._conservatism * excess
        self._critic_adam.descend(critic_loss.sum())

        actor_loss = self._improve(now, self.critics.worst(batch.obs, now.action, batch.active)[..., 0])
        self._targets.follow(self.critics, self._target_rate)
        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss,
            "value": values.detach().mean((1, 2, 3)),
            "excess": excess.detach() / self.critics.count,
            "entropy": -now.density.detach().mean(-1),
        }

    def _any_value(self, batch: Batch) -> Tensor:
        """Logarithm of the mean of exp(Q) over all the actions of each home, [S, critics, B].

        It is close to the largest value that any action has. Each sample is divided by the density with which it was drawn.
        """
        import torch

        homes, actions = batch.action.shape[1:]
        with torch.no_grad():
            anywhere = 2 * self._noise.uniform(self._sampled, homes, actions) - 1
            chosen, densities = [anywhere], [-log(2) * batch.active.sum(-1)[:, None].expand(-1, self._sampled, -1)]
            for obs in (batch.obs, batch.next_obs):
                noise = self._noise.normal(self._sampled, homes, actions).transpose(0, 1)
                action, density = self.policy.act(obs, batch.active, noise)  # [samples, S, B, A] and [samples, S, B]
                chosen.append(action.transpose(0, 1))
                densities.append(density.transpose(0, 1))
            action, density = torch.cat(chosen, 1), torch.cat(densities, 1)
        samples = action.shape[1]
        obs, active = (part.repeat(1, samples, 1) for part in (batch.obs, batch.active))
        values = self.critics(obs, action.flatten(1, 2), active).view(-1, self.critics.count, samples, homes)
        if self._calibrated:
            values = values.maximum((self._scale[:, None] * batch.observed)[:, None, None])
        return (values - density[:, None]).logsumexp(2) - log(samples)


def _build(settings: CqlSettings) -> LearnerFactory:
    return partial(Cql, settings)


COMPONENT = Component("cql", CqlSettings, _build)

if TYPE_CHECKING:
    _contract: type[OffPolicyLearner] = Cql
