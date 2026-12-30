"""What SAC and CQL share: a squashed policy that is paid for its entropy, critics and their targets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

from energypilot.agents._learner import BaseLearner
from energypilot.agents._settings import CriticSettings, NotNegative

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor, device

    from energypilot.contracts.learning import Batch, LearnerShape


class SoftSettings(CriticSettings):
    entropy: Literal["auto"] | NotNegative = "auto"  # what it is worth. "auto" looks for minus the number of active actions


class Proposal(NamedTuple):
    """What the policy would do now in the homes of a batch. The gradient goes through the first two."""

    action: Tensor  # [S, B, A]
    density: Tensor  # [S, B], its logarithm
    worth: Tensor  # [S, 1], of the entropy in this step


class SoftLearner(BaseLearner):
    def __init__(self, settings: SoftSettings, shape: LearnerShape, seeds: Sequence[int], where: device, *, costs: int) -> None:
        """The critics tell apart so many ``costs``. With none, whoever inherits has already taken them from the reward."""
        super().__init__(shape, seeds, where)
        import torch
        from torch import nn

        from energypilot.agents._critics import Critics
        from energypilot.networks.ensemble import ensemble_mlp
        from energypilot.networks.heads import SquashedNormal

        actor_rate, critic_rate = self._each(settings, "actor_rate", "critic_rate")
        self._discount, self._target_rate, self._scale = self._each(settings, "discount", "target_rate", "reward_scale")
        self.policy = SquashedNormal(ensemble_mlp([shape.features, *settings.hidden, 2 * shape.actions], self._weights))
        self._actor_adam = self._teach({"policy": self.policy}, actor_rate)
        self.critics = Critics(shape, costs, settings.critics, settings.hidden, self._weights, layer_norm=settings.layer_norm)
        self._critic_adam = self._teach({"critics": self.critics}, critic_rate.repeat_interleave(settings.critics))
        self._targets = self.critics.target()
        self._keep("targets", self._targets)

        self._fixed_worth = None if settings.entropy == "auto" else self._each(settings, "entropy")[0][:, None]
        if self._fixed_worth is None:
            self._log_worth = nn.Parameter(torch.zeros(shape.members, 1, 1, device=where))
            self._entropy_adam = self._teach({"entropy": nn.ParameterDict({"log_worth": self._log_worth})}, actor_rate)

    def _propose(self, batch: Batch) -> Proposal:
        """It also adjusts what the entropy is worth, for the next step."""
        action, density = self.policy.act(batch.obs, batch.active, self._noise.normal(*batch.action.shape[1:]))
        if self._fixed_worth is not None:
            return Proposal(action, density, self._fixed_worth)
        worth = self._log_worth.detach().exp()[..., 0]
        # Above zero, the policy is more closed than wanted, and its entropy becomes more valuable.
        lacking = density.detach() - batch.active.sum(-1)
        self._entropy_adam.descend(-(self._log_worth[..., 0] * lacking).mean(-1).sum())
        return Proposal(action, density, worth)

    def _improve(self, proposal: Proposal, value: Tensor) -> Tensor:
        """One step of the policy towards a higher ``value`` [S, B] of what it proposes. Returns its loss [S]."""
        loss = (proposal.worth * proposal.density - value).mean(-1)
        self._actor_adam.descend(loss.sum())
        return loss.detach()
