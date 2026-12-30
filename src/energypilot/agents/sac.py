"""Soft actor-critic: it learns from any transition and keeps its policy as open as it can.

Haarnoja et al. (2018), https://arxiv.org/abs/1812.05905. The order inside a step is the one of Stable-Baselines3.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from energypilot.agents._soft import SoftLearner, SoftSettings
from energypilot.registry import Component

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor, device

    from energypilot.contracts.learning import Batch, LearnerFactory, LearnerShape, OffPolicyLearner


class SacSettings(SoftSettings):
    pass


class Sac(SoftLearner):
    def __init__(self, settings: SacSettings, shape: LearnerShape, seeds: Sequence[int], where: device) -> None:
        super().__init__(settings, shape, seeds, where, costs=shape.budgets)

    def update(self, batch: Batch) -> Mapping[str, Tensor]:
        import torch

        from energypilot.agents._critics import bellman_error
        from energypilot.agents._losses import net_of_costs

        now = self._propose(batch)
        with torch.no_grad():
            after, density = self.policy.act(batch.next_obs, batch.next_active, self._noise.normal(*batch.action.shape[1:]))
            following = self._targets.worst(batch.next_obs, after, batch.next_active)
            following[..., 0] -= now.worth * density  # the entropy is a reward and not a cost
            signals = torch.cat([batch.reward[..., None], batch.cost], -1)
            alive = (self._discount[:, None] * (1 - batch.terminal))[..., None]
            target = self._scale[:, None, None] * signals + alive * following
        values = self.critics.apart(batch.obs, batch.action, batch.active)
        wanted = (target[..., :1], target[..., 1:])  # without costs, the second is empty and no critic asks for it
        critic_loss = 0.5 * torch.stack([bellman_error(*pair) for pair in zip(values, wanted, strict=False)]).sum(0)
        self._critic_adam.descend(critic_loss.sum())

        expected = self.critics.worst(batch.obs, now.action, batch.active)
        actor_loss = self._improve(now, net_of_costs(expected[..., 0], expected[..., 1:], self._prices))
        self._targets.follow(self.critics, self._target_rate)
        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss,
            "value": expected[..., 0].detach().mean(-1),
            "entropy": -now.density.detach().mean(-1),
            "entropy_worth": now.worth[:, 0],
        }


def _build(settings: SacSettings) -> LearnerFactory:
    return partial(Sac, settings)


COMPONENT = Component("sac", SacSettings, _build)

if TYPE_CHECKING:
    _contract: type[OffPolicyLearner] = Sac
