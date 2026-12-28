"""What an algorithm has to fulfil, with numbers that mean nothing."""

from collections.abc import Mapping
from inspect import signature
from typing import cast

import torch
from torch import Generator, Tensor

from energypilot.contracts.learning import Batch, LearnerFactory, LearnerShape, OffPolicyLearner, OnPolicyLearner, Rollout

type Learner = OffPolicyLearner | OnPolicyLearner
type Lesson = Batch | Rollout

SHAPE = LearnerShape(members=3, features=5, actions=2, budgets=2)
HOMES, ROWS = 16, 8


def check_learner(factory: LearnerFactory) -> None:
    cpu = torch.device("cpu")
    learner, twin, stranger = (factory(SHAPE, seeds, cpu) for seeds in ((0, 1, 2), (0, 1, 2), (7, 8, 9)))
    noise = Generator().manual_seed(0)
    obs = torch.randn(SHAPE.members, HOMES, SHAPE.features, generator=noise)
    assert learner.shape == SHAPE
    _check_policy(learner, obs, noise)
    lesson = _rollout(learner, noise) if _learns_from_windows(learner) else _batch(obs, noise)

    prices = torch.full((SHAPE.members, SHAPE.budgets), 0.5)
    twin.set_multipliers(prices.clone())
    learner.set_multipliers(prices)
    prices.zero_()
    _check_diagnostics(_teach(learner, lesson))
    _teach(twin, lesson)
    assert _agree(learner, twin, obs), "the same seeds and multipliers do not give the same learner; were they copied?"

    assert not _agree(learner, stranger, obs), "the seeds change nothing"
    stranger.load_state(learner.state())
    stranger.set_multipliers(torch.full((SHAPE.members, SHAPE.budgets), 0.5))
    assert _agree(learner, stranger, obs), "a loaded state does not give the same policy"
    for student in (learner, stranger):
        _teach(student, lesson)
    assert _agree(learner, stranger, obs), "the state is not enough to go on as if nothing had stopped"


def _learns_from_windows(learner: Learner) -> bool:
    """By the name that the contract gives to what ``update`` takes. An algorithm of the other kind may have values too."""
    return "rollout" in signature(learner.update).parameters


def _agree(one: Learner, other: Learner, obs: Tensor) -> bool:
    return torch.equal(one.policy.mean(obs), other.policy.mean(obs))


def _teach(learner: Learner, lesson: Lesson) -> Mapping[str, Tensor]:
    torch.manual_seed(0)  # some algorithms draw their noise from here  # pyright: ignore[reportUnknownMemberType]
    if isinstance(lesson, Batch):
        return cast("OffPolicyLearner", learner).update(lesson)
    return cast("OnPolicyLearner", learner).update(lesson)


def _check_diagnostics(told: Mapping[str, Tensor]) -> None:
    assert told, "update gives no diagnostics"
    for name, value in told.items():
        assert value.shape == (SHAPE.members,), f"{name} has the shape {tuple(value.shape)}, not one value per network"
        assert value.isfinite().all(), f"{name} is not finite"


def _check_policy(learner: Learner, obs: Tensor, noise: Generator) -> None:
    policy, active = learner.policy, torch.ones(SHAPE.members, HOMES, SHAPE.actions)
    active[:, ::2, 1] = 0.0  # half of the homes have no car
    with torch.no_grad():
        action, density = policy.sample(obs, active, noise)
        again = policy.log_prob(obs, action, active)
        moved = policy.log_prob(obs, torch.where(active > 0, action, 0.5 * action), active)
    assert policy.mean(obs).shape == action.shape == active.shape
    assert density.shape == again.shape == (SHAPE.members, HOMES)
    assert action.isfinite().all()
    torch.testing.assert_close(again, density, rtol=1e-3, atol=1e-3, msg=lambda why: f"sample and log_prob disagree. {why}")
    torch.testing.assert_close(moved, density, rtol=1e-3, atol=1e-3, msg=lambda why: f"a number without effect counts. {why}")


def _batch(obs: Tensor, noise: Generator) -> Batch:
    homes = (SHAPE.members, HOMES)
    return Batch(
        obs=obs,
        action=torch.rand(*homes, SHAPE.actions, generator=noise) * 2 - 1,
        active=torch.ones(*homes, SHAPE.actions),
        reward=torch.randn(homes, generator=noise),
        cost=torch.rand(*homes, SHAPE.budgets, generator=noise),
        next_obs=torch.randn(obs.shape, generator=noise),
        next_active=torch.ones(*homes, SHAPE.actions),
        terminal=torch.zeros(homes),
        observed=torch.full(homes, -torch.inf),
    )


def _rollout(learner: Learner, noise: Generator) -> Rollout:
    window = (SHAPE.members, ROWS, HOMES)
    obs, active = torch.randn(*window, SHAPE.features, generator=noise), torch.ones(*window, SHAPE.actions)
    with torch.no_grad():
        action, density = learner.policy.sample(obs.flatten(1, 2), active.flatten(1, 2), noise)
        value = cast("OnPolicyLearner", learner).value(obs.flatten(1, 2)).view(*window, 1 + SHAPE.budgets)
    cut = torch.zeros(window)
    cut[:, -1] = 1.0
    return Rollout(
        obs=obs,
        action=action.view(*window, SHAPE.actions),
        active=active,
        log_prob=density.view(window),
        reward=torch.randn(window, generator=noise),
        cost=torch.rand(*window, SHAPE.budgets, generator=noise),
        value=value,
        next_value=value.roll(-1, 1),
        cut=cut,
    )
