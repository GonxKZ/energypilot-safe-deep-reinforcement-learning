"""IQL: a problem of one state with its exact solution, the small problems and what each setting does."""

from dataclasses import replace
from math import sqrt
from typing import Any

import numpy as np
import pytest
import torch
from scipy import stats
from torch import Tensor

from energypilot.contracts.learning import Batch
from tests.agents import probes
from tests.agents.lessons import batch, build, gap, shaped, teach, tempting, weights

ACTIONS = probes.every_action(2, 128)
EXPECTILE, BETA, BEST = [0.7, 0.9], [3.0, 10.0], 0.3


def test_it_reaches_the_solution_of_a_problem_of_one_state() -> None:
    """The value of the state is the expectile of the rewards. The policy counts each action exp(beta (r - V)) times, and with a
    reward of -(a - c)^2 that is a truncated normal with its centre in c and a deviation of 1 / sqrt(2 beta)."""
    options: dict[str, Any] = {"hidden": [32, 32], "critic_rate": 3e-3, "target_rate": 0.05, "decay_steps": 2500}
    learner = build("iql", shaped(2, features=1, actions=1), (1, 2), expectile=EXPECTILE, beta=BETA, actor_rate=1e-2, **options)
    lesson = probes.one_state(ACTIONS, -(ACTIONS - BEST).square())

    for _ in range(2500):
        learner.update(lesson)

    paid = lesson.reward[0].double().numpy()
    exact = torch.tensor([stats.expectile(paid, level) for level in EXPECTILE], dtype=torch.float32)
    torch.testing.assert_close(
        learner.critics(lesson.obs, lesson.action, lesson.active)[:, 0, :, 0], lesson.reward, rtol=0, atol=1e-2
    )
    torch.testing.assert_close(learner.values(lesson.obs)[:, 0, 0], exact, rtol=0, atol=1e-2)
    torch.testing.assert_close(learner.policy.mean(lesson.obs)[:, 0, 0], torch.tensor([BEST, BEST]), rtol=0, atol=1e-2)
    torch.testing.assert_close(
        learner.policy.deviation[:, 0, 0], torch.tensor([1 / sqrt(2 * beta) for beta in BETA]), rtol=0, atol=1e-2
    )


def test_it_solves_the_small_problems() -> None:
    options: dict[str, Any] = {"hidden": [32, 32], "actor_rate": 3e-3, "critic_rate": 3e-3, "target_rate": 0.05}
    learner = build("iql", probes.SHAPE, probes.SEEDS, discount=probes.DISCOUNT, beta=10.0, **options)

    for turn in range(800):
        learner.update(probes.batch(turn))

    mean = learner.policy.mean(probes.SEEN)
    probes.check_values(learner.critics.worst(probes.SEEN, mean, torch.ones_like(mean))[..., 0], tolerance=0.05)
    probes.check_values(learner.values(probes.SEEN)[..., 0], tolerance=0.05)
    probes.check_policy(mean, tolerance=0.05)


def test_the_expectile_decides_how_optimistic_a_value_is() -> None:
    """The rewards of the record go from 0 to 1. With 0.5 the value is their mean, and with 0.95 it is close to the largest."""
    learner = build("iql", shaped(2, features=1, actions=1), (1, 1), expectile=[0.5, 0.95], critic_rate=3e-3, target_rate=1.0)
    lesson = probes.one_state(ACTIONS, (ACTIONS + 1) / 2)

    for _ in range(800):
        learner.update(lesson)

    exact = torch.tensor([0.5, float(stats.expectile(np.linspace(0, 1, 10_001), 0.95))])
    torch.testing.assert_close(learner.values(lesson.obs)[:, 0, 0], exact, rtol=0, atol=0.02)


def test_with_a_beta_of_zero_it_is_a_cloner() -> None:
    learner = build("iql", shaped(2), (1, 2), beta=0.0, decay_steps=None)
    cloner = build("cloning", shaped(2), (1, 2))

    for each in (learner, cloner):
        teach(each, (1, 2), range(20))

    assert gap(weights(learner, "policy."), weights(cloner, "policy.")) == 0.0


def test_the_actor_stops_when_its_rate_has_fallen_and_the_critics_go_on() -> None:
    learner = build("iql", shaped(2), (1, 2), decay_steps=5)
    start = weights(learner, "policy.")
    teach(learner, (1, 2), range(6))
    stopped, critics = weights(learner, "policy."), weights(learner, "critics.")

    teach(learner, (1, 2), range(6, 9))

    assert gap(start, stopped) > 1e-3
    assert gap(stopped, weights(learner, "policy.")) == 0.0
    assert gap(critics, weights(learner, "critics.")) > 1e-4


def test_no_example_counts_more_than_a_hundred() -> None:
    """Without that limit, a reward far above the rest would leave the policy with a single example, or with none."""
    learner = build("iql", shaped(2), (1, 1), beta=[1.0, 1000.0])

    def prize(lesson: Batch) -> Batch:
        return replace(lesson, reward=100 * lesson.reward)

    told = teach(learner, (1, 1), range(300), prize)

    assert told["clipped"][0] < 0.5 < told["clipped"][1] + 0.4
    assert all(value.isfinite().all() for value in told.values())


def test_a_large_price_drives_the_policy_away_from_the_cost() -> None:
    learner = build("iql", shaped(2, budgets=1), (1, 1), beta=10.0, actor_rate=3e-3, critic_rate=3e-3, target_rate=0.05)
    learner.set_multipliers(torch.tensor([[0.0], [4.0]]))

    teach(learner, (1, 1), range(600), tempting)

    free, warned = learner.policy.mean(torch.zeros(2, 1, 4))[:, 0]
    assert free[0] > 0.5
    assert warned[0] < -0.5
    assert warned[1] > 0.0


def test_the_critics_only_look_at_actions_of_the_record(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = build("iql", shaped(2), (1, 2))
    seen: list[Tensor] = []
    look = learner.critics.forward

    def watched(obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        seen.append(action)
        return look(obs, action, active)

    monkeypatch.setattr(learner.critics, "forward", watched)
    lesson = batch(shaped(2), (1, 2), 0)
    learner.update(lesson)

    assert len(seen) == 1
    assert seen[0] is lesson.action
