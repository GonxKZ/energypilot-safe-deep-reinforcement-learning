"""The pieces that several algorithms share and that a setting takes away: critics, targets, layer norm and reward scale."""

from dataclasses import replace
from typing import Any

import pytest
import torch

from energypilot.contracts.learning import Batch
from tests.agents.lessons import batch, build, gap, shaped, teach, weights

with_targets = pytest.mark.parametrize("name", ["sac", "iql", "cql"])


@with_targets
@pytest.mark.parametrize("count", [1, 3])
def test_a_network_has_as_many_critics_as_it_is_asked(name: str, count: int) -> None:
    learner, lesson = build(name, shaped(2), (1, 2), critics=count), batch(shaped(2), (1, 2), 0)

    values = learner.critics(lesson.obs, lesson.action, lesson.active)
    teach(learner, (1, 2), range(1))

    assert values.shape == (2, count, 32, 1)
    assert learner.critics.worst(lesson.obs, lesson.action, lesson.active).shape == (2, 32, 1)


@with_targets
def test_with_a_target_rate_of_one_the_targets_are_the_critics(name: str) -> None:
    learner = build(name, shaped(2), (1, 2), target_rate=[1.0, 0.005])

    teach(learner, (1, 2), range(5))

    critics, targets = weights(learner, "critics."), weights(learner, "targets.")
    for critic, target in zip(critics.values(), targets.values(), strict=True):
        assert torch.equal(critic[:2], target[:2])  # the two critics of the first network
        assert not torch.equal(critic[2:], target[2:])


@pytest.mark.parametrize("name", ["ppo", "sac", "iql", "cql"])
def test_layer_norm_goes_in_the_critics_and_not_in_the_policy(name: str) -> None:
    usual, calm = (build(name, shaped(2, budgets=1), (1, 2), layer_norm=norm) for norm in (False, True))

    parts = [{key.split(".")[0] for key in weights(learner) if key.endswith(".scale")} for learner in (usual, calm)]

    judges = {key.split(".")[0] for key in weights(calm)} - {"policy"}
    assert parts == [set(), judges]


@pytest.mark.parametrize("name", ["ppo", "sac", "iql", "cql"])
def test_twice_the_scale_is_twice_the_reward_and_the_costs(name: str) -> None:
    scaled, usual = build(name, shaped(2, budgets=1), (1, 2), reward_scale=[2.0, 1.0]), build(name, shaped(2, budgets=1), (1, 2))

    def doubled(lesson: Any) -> Any:
        reward, cost = lesson.reward.clone(), lesson.cost.clone()
        reward[0], cost[0] = 2 * reward[0], 2 * cost[0]
        return replace(lesson, reward=reward, cost=cost)

    teach(scaled, (1, 2), range(5))
    teach(usual, (1, 2), range(5), doubled)

    assert gap(weights(scaled), weights(usual)) == 0.0


def test_the_observed_return_is_scaled_too() -> None:
    options: dict[str, Any] = {"calibrated": True, "conservatism": 5.0}
    scaled, usual = build("cql", shaped(1), (1,), reward_scale=2.0, **options), build("cql", shaped(1), (1,), **options)

    def seen(lesson: Batch, times: float) -> Batch:
        return replace(lesson, reward=times * lesson.reward, observed=times * lesson.reward - 0.1 * times)

    teach(scaled, (1,), range(5), lambda lesson: seen(lesson, 1.0))
    teach(usual, (1,), range(5), lambda lesson: seen(lesson, 2.0))

    assert gap(weights(scaled), weights(usual)) == 0.0
