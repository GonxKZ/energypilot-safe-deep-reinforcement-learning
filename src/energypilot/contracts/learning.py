"""Tensors and interfaces of the learned controls. The network axis S always goes first.

``active`` is 1 where an action number has an effect. The charger of an absent car has none, and neither its entropy
nor its density may count.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from torch import Generator, Tensor, device


@dataclass(frozen=True, slots=True, kw_only=True)
class LearnerShape:
    members: int  # S
    features: int  # F
    actions: int  # A
    budgets: int  # M


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Batch:
    """Transitions of single homes. ``action`` is what the policy proposed, before the safety layer."""

    obs: Tensor  # [S, B, F]
    action: Tensor  # [S, B, A] in [-1, 1]
    active: Tensor  # [S, B, A]
    reward: Tensor  # [S, B] already divided by the scale of the scenario
    cost: Tensor  # [S, B, M]
    next_obs: Tensor  # [S, B, F]
    next_active: Tensor  # [S, B, A]
    terminal: Tensor  # [S, B] 1 only if nothing follows; a cut window is not an end
    observed: Tensor  # [S, B] discounted return that followed in the record; -inf if unknown. Only calibrated CQL reads it


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Rollout:
    """K consecutive rows of E homes per network. ``next_value`` already looks past the cut of a window."""

    obs: Tensor  # [S, K, E, F]
    action: Tensor  # [S, K, E, A]
    active: Tensor  # [S, K, E, A]
    log_prob: Tensor  # [S, K, E]
    reward: Tensor  # [S, K, E]
    cost: Tensor  # [S, K, E, M]
    value: Tensor  # [S, K, E, 1 + M] reward first
    next_value: Tensor  # [S, K, E, 1 + M]
    cut: Tensor  # [S, K, E] 1 where the window ended after this row


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Trajectories:
    """Whole recorded windows of single homes, for the estimators that work without interacting."""

    obs: Tensor  # [n, T + 1, F]
    action: Tensor  # [n, T, A]
    active: Tensor  # [n, T + 1, A]
    reward: Tensor  # [n, T]
    cost: Tensor  # [n, T, M]
    log_mu: Tensor  # [n, T] density of the proposed action under the control that recorded it
    week: Tensor  # [n] integer; windows of the same calendar week share weather and prices, so they count as one


class Policy(Protocol):
    def mean(self, obs: Tensor) -> Tensor:
        """Action without noise, [S, B, A]."""
        ...

    def sample(self, obs: Tensor, active: Tensor, generator: Generator | None = None) -> tuple[Tensor, Tensor]:
        """Action [S, B, A] and the log-density [S, B] of its active numbers."""
        ...

    def log_prob(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor: ...


class Learner(Protocol):
    @property
    def shape(self) -> LearnerShape: ...

    @property
    def policy(self) -> Policy: ...

    def set_multipliers(self, multipliers: Tensor) -> None:
        """Prices of the service budgets, [S, M]; copied in place."""
        ...

    def state(self) -> dict[str, Tensor]:
        """Weights, targets, optimizer moments and counters: enough to go on as if nothing had stopped."""
        ...

    def load_state(self, state: Mapping[str, Tensor]) -> None: ...


class OffPolicyLearner(Learner, Protocol):
    """``update`` can run inside a captured CUDA graph: fixed shapes, nothing read back to Python, no branch on data."""

    def update(self, batch: Batch) -> Mapping[str, Tensor]:
        """One gradient step for every network. Returns diagnostics of shape [S]."""
        ...


class OnPolicyLearner(Learner, Protocol):
    def value(self, obs: Tensor) -> Tensor:
        """[S, B, 1 + M]"""
        ...

    def update(self, rollout: Rollout) -> Mapping[str, Tensor]: ...


class LearnerFactory(Protocol):
    """What the component of an algorithm builds. ``seeds`` has one number per network."""

    def __call__(self, shape: LearnerShape, seeds: Sequence[int], where: device) -> OffPolicyLearner | OnPolicyLearner: ...
