"""Proximal policy optimization: it learns from what its own policy has just done, without going far from it in one go.

Schulman et al. (2017), https://arxiv.org/abs/1707.06347. The starting values are the usual ones, collected in
https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/.
"""

from __future__ import annotations

from functools import partial
from math import sqrt
from typing import TYPE_CHECKING

from pydantic import PositiveInt

from energypilot.agents._learner import BaseLearner
from energypilot.agents._settings import NotNegative, Positive, Share
from energypilot.registry import Component, Settings

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor, device

    from energypilot.contracts.learning import LearnerFactory, LearnerShape, OnPolicyLearner, Rollout


class PpoSettings(Settings):
    hidden: tuple[PositiveInt, ...] = (64, 64)
    layer_norm: bool = False  # in the critics
    learning_rate: Positive = 3e-4
    passes: PositiveInt = 10  # over the same rows
    minibatches: PositiveInt = 32  # in each pass
    clip: Positive = 0.2  # beyond this change of its density, an action does not pull any more
    discount: Share = 0.99
    gae_lambda: Share = 0.95  # with 0 only the next row counts, and with 1 everything that is left of the window
    entropy: NotNegative = 0.0  # what it is worth
    value_weight: Positive = 0.5  # of the error of the critic, which shares the limit of the gradient with the policy
    gradient_limit: Positive = 0.5
    deviation: Positive = 1.0  # of the policy at the start
    reward_scale: Positive = 1.0  # of the costs too


class Ppo(BaseLearner):
    def __init__(self, settings: PpoSettings, shape: LearnerShape, seeds: Sequence[int], where: device) -> None:
        super().__init__(shape, seeds, where)
        from torch import nn

        from energypilot.networks.ensemble import ensemble_mlp
        from energypilot.networks.heads import FreeNormal

        self._passes, self._minibatches = settings.passes, settings.minibatches
        rate, limit, deviation = self._each(settings, "learning_rate", "gradient_limit", "deviation")
        self._discount, self._lambda, self._scale = self._each(settings, "discount", "gae_lambda", "reward_scale")
        self._clip, self._entropy, self._value_weight = self._each(settings, "clip", "entropy", "value_weight")

        def net(outputs: int, last: float, *, layer_norm: bool = False) -> nn.Sequential:
            sizes, gains = [shape.features, *settings.hidden, outputs], [*[sqrt(2)] * len(settings.hidden), last]
            return ensemble_mlp(sizes, self._weights, activation=nn.Tanh, gains=gains, layer_norm=layer_norm)

        self.policy = FreeNormal(net(shape.actions, 0.01), shape.actions, deviation)  # at first, the same in every home
        self._critic = net(1, 1.0, layer_norm=settings.layer_norm)
        self._adam = self._teach({"policy": self.policy, "critic": self._critic}, rate, eps=1e-5, limit=limit)
        # The costs have their own networks and their own limit. If they shared them, they would change what is learned about
        # the reward even when their price is zero.
        self._cost_critic = net(shape.budgets, 1.0, layer_norm=settings.layer_norm) if shape.budgets else None
        if self._cost_critic is not None:
            self._cost_adam = self._teach({"cost_critic": self._cost_critic}, rate, eps=1e-5, limit=limit)

    def value(self, obs: Tensor) -> Tensor:
        import torch

        critics = [self._critic] if self._cost_critic is None else [self._critic, self._cost_critic]
        return torch.cat([critic(obs) for critic in critics], -1)

    def update(self, rollout: Rollout) -> Mapping[str, Tensor]:
        import torch

        from energypilot.agents._losses import advantages

        count = rollout.reward[0].numel()
        if count < 2 * self._minibatches:  # with a single row, a part has no deviation to divide by
            raise ValueError(f"{count} rows do not fill {self._minibatches} minibatches")
        signals = self._scale[:, None, None, None] * torch.cat([rollout.reward[..., None], rollout.cost], -1)
        better = advantages(signals, rollout.value, rollout.next_value, rollout.cut, self._discount, self._lambda)
        rows = [
            part.flatten(1, 2)
            for part in (rollout.obs, rollout.action, rollout.active, rollout.log_prob, better, better + rollout.value)
        ]
        members = torch.arange(self.shape.members, device=self._where)[:, None]
        told: list[dict[str, Tensor]] = []
        for _ in range(self._passes):
            order = self._noise.order(count)
            told = [self._step(*(part[members, some] for part in rows)) for some in order.tensor_split(self._minibatches, 1)]
        return {name: torch.stack([each[name] for each in told]).mean(0) for name in told[0]}  # of the last pass

    def _step(
        self, obs: Tensor, action: Tensor, active: Tensor, before: Tensor, better: Tensor, returns: Tensor
    ) -> dict[str, Tensor]:
        """One gradient step with some of the rows of each network. ``before`` is the density with which they were proposed."""
        from energypilot.agents._losses import net_of_costs

        gain = net_of_costs(better[..., 0], better[..., 1:], self._prices)
        gain = (gain - gain.mean(1, keepdim=True)) / (gain.std(1, keepdim=True) + 1e-8)
        change = self.policy.log_prob(obs, action, active) - before
        ratio, clip = change.exp(), self._clip[:, None]
        policy_loss = -(gain * ratio).minimum(gain * ratio.clamp(1 - clip, 1 + clip)).mean(1)
        value_loss = (self._critic(obs) - returns[..., :1]).square().mean((1, 2))
        entropy = self.policy.entropy(active).mean(1)
        self._adam.descend((policy_loss - self._entropy * entropy + self._value_weight * value_loss).sum())
        if self._cost_critic is not None:
            cost_loss = (self._cost_critic(obs) - returns[..., 1:]).square().mean(1).sum(1)
            self._cost_adam.descend((self._value_weight * cost_loss).sum())
        return {
            "policy_loss": policy_loss.detach(),
            "value_loss": value_loss.detach(),
            "entropy": entropy.detach(),
            "divergence": (ratio - 1 - change).detach().mean(1),  # of the policy that proposed the actions, as a KL
            "clipped": ((ratio - 1).abs() > clip).float().mean(1),
        }


def _build(settings: PpoSettings) -> LearnerFactory:
    return partial(Ppo, settings)


COMPONENT = Component("ppo", PpoSettings, _build)

if TYPE_CHECKING:
    _contract: type[OnPolicyLearner] = Ppo
