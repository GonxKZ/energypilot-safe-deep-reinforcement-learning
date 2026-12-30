"""Invented lessons for the algorithms. Every number that a network sees depends only on its own seed and on the turn."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from inspect import signature
from typing import Any, cast

import torch
from pydantic import JsonValue
from torch import Generator, Tensor

from energypilot.contracts.learning import Batch, LearnerFactory, LearnerShape, OffPolicyLearner, OnPolicyLearner, Rollout
from energypilot.registry import discover

type Learner = OffPolicyLearner | OnPolicyLearner
type Lesson = Batch | Rollout

CPU = torch.device("cpu")
SMALL: dict[str, dict[str, JsonValue]] = {  # small networks and large steps, so that a few updates say something
    "ppo": {"hidden": [16, 16], "learning_rate": 1e-3, "passes": 2, "minibatches": 4},
    "sac": {"hidden": [16, 16], "actor_rate": 1e-3, "critic_rate": 1e-3},
    "cloning": {"hidden": [16, 16], "learning_rate": 1e-3},
    "iql": {"hidden": [16, 16], "actor_rate": 1e-3, "critic_rate": 1e-3},
    "cql": {"hidden": [16, 16], "actor_rate": 1e-3, "critic_rate": 1e-3},
}


def shaped(members: int, *, features: int = 4, actions: int = 2, budgets: int = 0) -> LearnerShape:
    return LearnerShape(members=members, features=features, actions=actions, budgets=budgets)


def build(name: str, shape: LearnerShape, seeds: Sequence[int], where: torch.device = CPU, **settings: Any) -> Any:
    """The learner of a component with its small networks, as somebody would ask for it in a file."""
    factory = cast("LearnerFactory", discover("energypilot.agents")[name].make(SMALL[name] | settings))
    return factory(shape, seeds, where)


class Draw:
    """Numbers [S, ...] of a turn, each network with its own generator."""

    def __init__(self, seeds: Sequence[int], turn: int) -> None:
        self._generators = [Generator().manual_seed(1000 * seed + turn) for seed in seeds]

    def normal(self, *shape: int) -> Tensor:
        return torch.stack([torch.randn(shape, generator=generator) for generator in self._generators])

    def uniform(self, *shape: int, low: float = 0.0, high: float = 1.0) -> Tensor:
        return low + (high - low) * torch.stack([torch.rand(shape, generator=generator) for generator in self._generators])


def batch(shape: LearnerShape, seeds: Sequence[int], turn: int, rows: int = 32) -> Batch:
    """Transitions of homes that prefer to copy the first numbers of what they see. A fifth of the actions have no effect."""
    draw = Draw(seeds, turn)
    obs, next_obs = draw.normal(rows, shape.features), draw.normal(rows, shape.features)
    action = draw.uniform(rows, shape.actions, low=-1.0)
    active, next_active = (draw.uniform(rows, shape.actions).gt(0.2).float() for _ in range(2))
    wanted = 0.5 * torch.tanh(obs[..., : shape.actions])
    return Batch(
        obs=obs,
        action=action,
        active=active,
        reward=-((action - wanted).square() * active).sum(-1),
        cost=(action[..., :1] * active[..., :1]).clamp(min=0.0).expand(-1, -1, shape.budgets),
        next_obs=next_obs,
        next_active=next_active,
        terminal=draw.uniform(rows).lt(0.1).float(),
        observed=torch.full((shape.members, rows), -torch.inf),
    )


def rollout(learner: OnPolicyLearner, seeds: Sequence[int], turn: int, rows: int = 8, homes: int = 12) -> Rollout:
    """A window of what the policy of ``learner`` would do in the same homes. It is cut in the middle and at the end."""
    shape, draw = learner.shape, Draw(seeds, turn)
    obs, last = draw.normal(rows, homes, shape.features), draw.normal(1, homes, shape.features)
    active = draw.uniform(rows, homes, shape.actions).gt(0.2).float()
    with torch.no_grad():
        action = learner.policy.mean(obs.flatten(1, 2)).view(active.shape) + 0.5 * draw.normal(rows, homes, shape.actions)
        log_prob = learner.policy.log_prob(obs.flatten(1, 2), action.flatten(1, 2), active.flatten(1, 2))
        value = learner.value(torch.cat([obs, last], 1).flatten(1, 2)).view(shape.members, rows + 1, homes, -1)
    cut = torch.zeros(shape.members, rows, homes)
    cut[:, rows // 2] = cut[:, -1] = 1.0
    wanted = 0.5 * torch.tanh(obs[..., : shape.actions])
    return Rollout(
        obs=obs,
        action=action,
        active=active,
        log_prob=log_prob.view(shape.members, rows, homes),
        reward=-((action - wanted).square() * active).sum(-1),
        cost=(action[..., :1] * active[..., :1]).clamp(min=0.0).expand(-1, -1, -1, shape.budgets),
        value=value[:, :-1],
        next_value=value[:, 1:],
        cut=cut,
    )


def teach(
    learner: Any, seeds: Sequence[int], turns: range, change: Callable[[Any], Lesson] = lambda lesson: lesson, *, homes: int = 32
) -> Mapping[str, Tensor]:
    """Some updates with the lessons of those turns. ``change`` may alter each one before it is taught."""
    from_windows = "rollout" in signature(learner.update).parameters
    told: Mapping[str, Tensor] = {}
    for turn in turns:
        lesson = rollout(learner, seeds, turn) if from_windows else batch(learner.shape, seeds, turn, homes)
        told = learner.update(change(lesson))
    return told


def tempting(lesson: Any) -> Any:
    """The first number pays one and costs as much. The second pays a half and costs nothing. Nothing follows a row."""
    first, second = lesson.action.clamp(-1, 1).unbind(-1)
    changes = {"active": torch.ones_like(lesson.active), "reward": first + 0.5 * second, "cost": (1 + first)[..., None]}
    if isinstance(lesson, Rollout):
        changes |= {"next_value": torch.zeros_like(lesson.next_value), "cut": torch.ones_like(lesson.cut)}
    else:
        changes |= {"terminal": torch.ones_like(lesson.terminal)}
    return replace(lesson, **changes)


def without_costs(lesson: Any) -> Any:
    """The same lesson for a learner without budgets."""
    changes = {"cost": lesson.cost[..., :0]}
    if isinstance(lesson, Rollout):
        changes |= {"value": lesson.value[..., :1], "next_value": lesson.next_value[..., :1]}
    return replace(lesson, **changes)


def weights(learner: Learner, part: str = "") -> dict[str, Tensor]:
    """What the networks weigh, without what else the state has."""
    return {
        name: value
        for name, value in learner.state().items()
        if name.startswith(part) and not name.startswith(("adam.", "noise", "multipliers", "entropy."))
    }


def gap(one: Mapping[str, Tensor], other: Mapping[str, Tensor]) -> float:
    """Largest difference between two groups of weights. If the second has more networks, only the first ones are compared."""
    assert one, "there is nothing to compare"
    assert one.keys() == other.keys()
    pairs = [(value, other[name]) for name, value in one.items() if value.numel()]
    return max((value - (twin[: len(value)] if value.dim() else twin)).abs().max().item() for value, twin in pairs)
