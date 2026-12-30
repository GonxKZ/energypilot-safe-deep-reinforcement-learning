"""Behavior cloning with its two policies, and how SAC and CQL go on from one of them."""

from dataclasses import replace
from typing import Any

import pytest
import torch
from torch import Tensor

from energypilot.contracts.learning import Batch
from tests.agents.lessons import batch, build, shaped, teach, tempting, weights

SEEDS = (1, 2)


def expert(lesson: Batch) -> Batch:
    """Its first number follows what it sees with a noise of 0.1, and the second is at an end of the box half of the time."""
    noise = 0.1 * torch.erfinv(0.998 * lesson.action) * 2**0.5  # the actions of the lesson were drawn from the whole box
    first = 0.6 * torch.tanh(lesson.obs[..., 0]) + noise[..., 0]
    second = torch.sign(lesson.obs[..., 1])
    return replace(lesson, action=torch.stack([first, second], -1).clamp(-1, 1), active=torch.ones_like(lesson.active))


@pytest.mark.parametrize("head", ["truncated", "tanh"])
def test_it_learns_to_do_what_the_expert_does(head: str) -> None:
    """Whoever did always the same would be at 0.33 of the first number and at 1 of the second."""
    learner = build("cloning", shaped(2), SEEDS, head=head, hidden=[32, 32], learning_rate=1e-2)

    teach(learner, SEEDS, range(400), expert, homes=256)

    lesson = expert(batch(shaped(2), SEEDS, 10_000, rows=500))
    first, second = learner.policy.mean(lesson.obs).unbind(-1)
    assert (first - 0.6 * torch.tanh(lesson.obs[..., 0])).abs().mean() < 0.1
    sure = lesson.obs[..., 1].abs() > 0.5  # away from the border between both ends
    assert (second - lesson.action[..., 1]).abs()[sure].mean() < 0.1


def test_the_truncated_policy_also_learns_how_sure_the_expert_is() -> None:
    learner = build("cloning", shaped(2), SEEDS, hidden=[32, 32], learning_rate=[1e-2, 1e-5])

    teach(learner, SEEDS, range(400), expert, homes=256)

    learned, not_yet = (deviation.item() for deviation in learner.policy.deviation[:, 0, 0])
    assert learned == pytest.approx(0.11, abs=0.03)  # its noise, and a little more for the error of the mean
    assert not_yet > 0.9


@pytest.mark.parametrize("name", ["sac", "cql"])
def test_an_actor_goes_on_from_the_squashed_policy_without_touching_a_weight(name: str) -> None:
    learner = build("cloning", shaped(2), SEEDS, head="tanh", deviation=[0.2, 0.5])
    teach(learner, SEEDS, range(20))
    actor = build(name, shaped(2), (7, 8))

    actor.load_state(actor.state() | weights(learner, "policy."))

    lesson = batch(shaped(2), SEEDS, 0)
    seen = (lesson.obs, lesson.action, lesson.active)
    assert torch.equal(actor.policy.mean(lesson.obs), learner.policy.mean(lesson.obs))
    assert torch.equal(actor.policy.log_prob(*seen), learner.policy.log_prob(*seen))


def test_the_squashed_policy_keeps_the_deviation_that_it_is_given() -> None:
    """The squared error says nothing about it, but the layers before the last move."""
    learner = build("cloning", shaped(2), SEEDS, head="tanh", deviation=[0.2, 0.5])

    teach(learner, SEEDS, range(50))

    active = torch.ones(2, 5000, 2)
    action, _ = learner.policy.sample(torch.zeros(2, 5000, 4), active, torch.Generator().manual_seed(0))
    spread = torch.atanh(action).std(1)
    torch.testing.assert_close(spread, torch.tensor([[0.2, 0.2], [0.5, 0.5]]), rtol=0.05, atol=0)


def test_the_policy_of_iql_does_not_fit_in_an_actor_of_sac() -> None:
    learner, actor = build("cloning", shaped(2), SEEDS), build("sac", shaped(2), SEEDS)

    with pytest.raises(ValueError, match=r"policy\.net\.4\.weight has the shape \(2, 16, 2\) and here it is \(2, 16, 4\)"):
        actor.load_state(actor.state() | weights(learner, "policy.net"))


def test_a_large_price_drives_the_policy_away_from_the_cost() -> None:
    """The record has every action, so without prices the policy stays in the middle of the box."""
    learner = build("cloning", shaped(2, budgets=1), (1, 1), learning_rate=3e-3)
    learner.set_multipliers(torch.tensor([[0.0], [4.0]]))

    teach(learner, (1, 1), range(500), tempting)

    free, warned = learner.policy.mean(torch.zeros(2, 1, 4))[:, 0]
    assert free.abs().max() < 0.35
    assert warned[0] < -0.6
    assert abs(warned[1] - free[1]) < 0.35


def told_with(price: float, **settings: Any) -> Tensor:
    learner = build("cloning", shaped(1, budgets=1), (1,), **settings)
    learner.set_multipliers(torch.tensor([[price]]))
    return teach(learner, (1,), range(1), tempting)["loss"]


@pytest.mark.parametrize("head", ["truncated", "tanh"])
def test_a_price_that_is_too_high_leaves_the_cheapest_example(head: str) -> None:
    """If each example counted exp(-price · cost), with such a price all of them would be zero."""
    assert told_with(1e6, head=head).abs() > 0
    assert told_with(1e6, head=head).isfinite()
