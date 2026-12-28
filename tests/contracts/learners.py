"""The smallest algorithm of each kind that fulfils its contract. They serve to test the checks, not to learn anything."""

from collections.abc import Mapping, Sequence
from math import log, pi

import torch
from torch import Generator, Tensor, nn

from energypilot.contracts.learning import (
    Batch,
    LearnerFactory,
    LearnerShape,
    OffPolicyLearner,
    OnPolicyLearner,
    Policy,
    Rollout,
)
from energypilot.networks.ensemble import descend, ensemble_mlp

SIGMA = 0.1


class Gaussian:
    def __init__(self, net: nn.Module) -> None:
        self._net = net

    def mean(self, obs: Tensor) -> Tensor:
        return torch.tanh(self._net(obs))

    def sample(self, obs: Tensor, active: Tensor, generator: Generator | None = None) -> tuple[Tensor, Tensor]:
        mean = self.mean(obs)
        action = mean + SIGMA * torch.randn(mean.shape, generator=generator)
        return action, self.log_prob(obs, action, active)

    def log_prob(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        distance = (action - self.mean(obs)) / SIGMA
        return ((-0.5 * distance**2 - log(SIGMA) - 0.5 * log(2 * pi)) * active).sum(-1)


class Learner:
    """What cloning and reinforcing share: a policy, prices for the budgets and an optimizer with its moments."""

    density: type[Gaussian] = Gaussian

    def __init__(self, shape: LearnerShape, seeds: Sequence[int], where: torch.device) -> None:
        generators = [Generator().manual_seed(seed) for seed in seeds]
        self._shape = shape
        self._net = ensemble_mlp([shape.features, 16, shape.actions], generators).to(where)
        self._optimizer = torch.optim.Adam(self._net.parameters(), lr=1e-2)
        self._prices = torch.zeros(shape.members, shape.budgets)
        self._policy = self.density(self._net)
        for parameter in self._net.parameters():
            self._optimizer.state[parameter] = {
                "step": torch.zeros(()),
                "exp_avg": torch.zeros_like(parameter),
                "exp_avg_sq": torch.zeros_like(parameter),
            }

    @property
    def shape(self) -> LearnerShape:
        return self._shape

    @property
    def policy(self) -> Policy:
        return self._policy

    def set_multipliers(self, multipliers: Tensor) -> None:
        self._prices.copy_(multipliers)

    def _tensors(self) -> dict[str, Tensor]:
        moments = {
            f"{name}.{moment}": value
            for name, parameter in self._net.named_parameters()
            for moment, value in self._optimizer.state[parameter].items()
        }
        return {name: parameter.data for name, parameter in self._net.named_parameters()} | moments

    def state(self) -> dict[str, Tensor]:
        return {name: value.clone() for name, value in self._tensors().items()}

    def load_state(self, state: Mapping[str, Tensor]) -> None:
        for name, value in self._tensors().items():
            value.copy_(state[name])


class Cloning(Learner):
    """Repeats the actions of the batch, less the dearer they are."""

    def update(self, batch: Batch) -> Mapping[str, Tensor]:
        weight = torch.exp(-(batch.cost * self._prices[:, None]).sum(-1))
        loss = -(weight * self._policy.log_prob(batch.obs, batch.action, batch.active)).mean(-1)
        descend(loss.sum(), self._optimizer)
        return {"loss": loss.detach()}


class Reinforce(Learner):
    """Does more of what gave more than usual. Its value is the mean of the observation, which knows nothing."""

    def value(self, obs: Tensor) -> Tensor:
        return obs.mean(-1, keepdim=True).expand(*obs.shape[:-1], 1 + self._shape.budgets)

    def update(self, rollout: Rollout) -> Mapping[str, Tensor]:
        paid = rollout.reward - (rollout.cost * self._prices[:, None, None]).sum(-1)
        gain = paid + 0.99 * rollout.next_value[..., 0] - rollout.value[..., 0]
        log_prob = self._policy.log_prob(rollout.obs.flatten(1, 2), rollout.action.flatten(1, 2), rollout.active.flatten(1, 2))
        loss = -(log_prob * gain.flatten(1)).mean(-1)
        descend(loss.sum(), self._optimizer)
        return {"loss": loss.detach()}


_off_policy: type[OffPolicyLearner] = Cloning
_on_policy: type[OnPolicyLearner] = Reinforce
_factories: tuple[LearnerFactory, ...] = (Cloning, Reinforce)
