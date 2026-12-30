"""PPO: the same step as Stable-Baselines3, the small problems whose answer is known and what each setting does."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from torch import Tensor

from energypilot.contracts.learning import Rollout
from tests.agents import baselines, probes
from tests.agents.lessons import Draw, batch, build, gap, rollout, shaped, teach, tempting, weights

ROWS, HOMES = 24, 16


def their_weights(model: Any) -> dict[str, Tensor]:
    policy = model.policy
    return {
        **baselines.as_ours([baselines.layers(policy.mlp_extractor.policy_net, [policy.action_net])], "policy.net."),
        **baselines.as_ours([baselines.layers(policy.mlp_extractor.value_net, [policy.value_net])], "critic."),
        "policy.log_deviation": policy.log_std.detach().view(1, 1, -1),
    }


def test_after_one_pass_it_weighs_the_same_as_the_one_of_stable_baselines() -> None:
    options: dict[str, Any] = {"learning_rate": 1e-3, "gae_lambda": 0.9}
    nets = {"net_arch": {"pi": [64, 64], "vf": [64, 64]}}
    model = baselines.theirs(
        PPO, HOMES, n_steps=ROWS, batch_size=ROWS * HOMES, n_epochs=1, gamma=0.98, policy_kwargs=nets, **options
    )
    shape = shaped(1, features=baselines.FEATURES, actions=baselines.ACTIONS)
    ours = build("ppo", shape, (0,), hidden=[64, 64], passes=1, minibatches=1, discount=0.98, **options)
    start = {name: value.clone() for name, value in their_weights(model).items()}
    ours.load_state(ours.state() | start)

    # The same window for both. Theirs marks the row that begins an episode, and ours the one that ends it.
    draw, buffer = Draw((0,), 0), model.rollout_buffer
    obs, reward, ends = (
        draw.normal(ROWS + 1, HOMES, baselines.FEATURES),
        draw.normal(ROWS, HOMES),
        draw.uniform(ROWS, HOMES) < 0.1,
    )
    seen = obs[:, :-1].flatten(1, 2)
    with torch.no_grad():
        value = ours.value(obs.flatten(1, 2)).view(1, ROWS + 1, HOMES, 1)
        action = ours.policy.mean(seen) + 0.8 * draw.normal(ROWS * HOMES, baselines.ACTIONS)
        log_prob = ours.policy.log_prob(seen, action, torch.ones_like(action)).view(1, ROWS, HOMES)
    action = action.view(1, ROWS, HOMES, baselines.ACTIONS)
    begins = np.concatenate([np.zeros((1, HOMES)), ends[0, :-1].numpy()])
    for row in range(ROWS):
        buffer.add(*(part[0, row].numpy() for part in (obs, action, reward)), begins[row], value[0, row], log_prob[0, row])
    buffer.compute_returns_and_advantage(value[0, -1], ends[0, -1].numpy())
    cut = ends.float()
    cut[:, -1] = 1.0
    lesson = Rollout(
        obs=obs[:, :-1],
        action=action,
        active=torch.ones_like(action),
        log_prob=log_prob,
        reward=reward,
        cost=torch.zeros(1, ROWS, HOMES, 0),
        value=value[:, :-1],
        next_value=value[:, 1:] * ~ends[..., None],
        cut=cut,
    )

    model.train()
    ours.update(lesson)

    assert gap(their_weights(model), weights(ours)) < 1e-5
    assert gap(start, weights(ours)) > 9e-4  # the first step of Adam moves every weight by its rate


def test_it_solves_the_small_problems() -> None:
    options: dict[str, Any] = {"hidden": [32, 32], "learning_rate": 3e-3, "passes": 5, "minibatches": 2}
    learner = build("ppo", probes.SHAPE, probes.SEEDS, discount=probes.DISCOUNT, gae_lambda=1.0, **options)

    for turn in range(120):
        learner.update(probes.rollout(learner, turn))

    probes.check_values(learner.value(probes.SEEN)[..., 0], tolerance=0.02)
    probes.check_policy(learner.policy.mean(probes.SEEN), tolerance=0.05)


def test_a_large_price_drives_the_policy_away_from_the_cost() -> None:
    learner = build("ppo", shaped(2, budgets=1), (1, 1), learning_rate=3e-3, discount=0.0, deviation=0.4)
    learner.set_multipliers(torch.tensor([[0.0], [4.0]]))

    teach(learner, (1, 1), range(150), tempting)

    free, warned = learner.policy.mean(torch.zeros(2, 1, 4))[:, 0]
    assert free.min() > 0.5
    assert warned[0] < -0.5
    assert warned[1] > 0.5


def flat(lesson: Rollout, reward: float, costs: list[float]) -> Rollout:
    """Every row pays the same and is a window of its own."""
    return replace(
        lesson,
        reward=torch.full_like(lesson.reward, reward),
        cost=torch.tensor(costs).expand_as(lesson.cost),
        next_value=torch.zeros_like(lesson.next_value),
        cut=torch.ones_like(lesson.cut),
    )


def test_the_costs_have_their_own_values() -> None:
    learner = build("ppo", shaped(1, budgets=2), (1,), learning_rate=1e-2, passes=10)

    teach(learner, (1,), range(20), lambda lesson: flat(lesson, -1.0, [0.3, 2.0]))

    torch.testing.assert_close(learner.value(torch.zeros(1, 1, 4))[0, 0], torch.tensor([-1.0, 0.3, 2.0]), rtol=0, atol=0.05)


def test_lambda_decides_how_far_a_reward_travels() -> None:
    """Only the last row pays. With 0, the first row learns nothing from it; with 1, it learns the whole reward."""
    options: dict[str, Any] = {"discount": 1.0, "learning_rate": 3e-3, "passes": 20, "minibatches": 1}
    learner = build("ppo", shaped(2), (1, 1), gae_lambda=[0.0, 1.0], **options)

    def late(lesson: Rollout) -> Rollout:
        reward, cut, obs = (torch.zeros_like(part) for part in (lesson.reward, lesson.cut, lesson.obs))
        reward[:, -1], cut[:, -1], obs[:, 0] = 5.0, 1.0, 1.0  # the first row can be told from the others
        nothing = torch.zeros_like(lesson.value)
        return replace(lesson, obs=obs, reward=reward, cut=cut, value=nothing, next_value=nothing)

    teach(learner, (1, 1), range(20), late)

    near, far = learner.value(torch.ones(2, 1, 4))[:, 0, 0]
    assert abs(near) < 0.1
    assert abs(far - 5) < 0.1


def test_an_entropy_bonus_keeps_the_policy_open() -> None:
    learner = build("ppo", shaped(2), (1, 1), entropy=[0.0, 0.5], learning_rate=3e-3)

    teach(learner, (1, 1), range(30))

    closed, kept = learner.state()["policy.log_deviation"].mean((1, 2))
    assert kept > closed + 0.1


def test_a_smaller_clip_leaves_the_policy_nearer() -> None:
    options: dict[str, Any] = {"learning_rate": 3e-3, "passes": 20, "minibatches": 1}
    learner = build("ppo", shaped(2), (1, 1), clip=[0.02, 0.5], **options)

    told = teach(learner, (1, 1), range(1))

    assert told["divergence"][0] < 0.2 * told["divergence"][1]
    assert told["clipped"][0] > told["clipped"][1]


def test_every_sample_is_used_even_if_the_parts_are_not_equal(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = build("ppo", shaped(1), (1,), passes=3, minibatches=7)
    seen: list[int] = []
    look = learner.policy.log_prob

    def counted(obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        seen.append(obs.shape[1])
        return look(obs, action, active)

    lesson = rollout(learner, (1,), 0)  # 96 rows
    monkeypatch.setattr(learner.policy, "log_prob", counted)
    learner.update(lesson)

    assert len(seen) == 21
    assert sum(seen) == 3 * 96
    assert set(seen) == {13, 14}


def test_a_window_that_does_not_fill_its_minibatches_is_told() -> None:
    """A part with a single row has no deviation, and every weight would stop being a number."""
    learner = build("ppo", shaped(1), (1,), minibatches=49)

    with pytest.raises(ValueError, match="96 rows do not fill 49 minibatches"):
        teach(learner, (1,), range(1))


def test_its_diagnostics_say_how_far_the_policy_moved() -> None:
    learner = build("ppo", shaped(2), (1, 1), learning_rate=[1e-5, 3e-3], passes=5)

    told = teach(learner, (1, 1), range(1))

    assert set(told) == {"policy_loss", "value_loss", "entropy", "divergence", "clipped"}
    assert told["divergence"][1] > 100 * told["divergence"][0].abs()
    assert 0.0 <= told["clipped"][0] < told["clipped"][1] <= 1.0


def test_it_starts_by_doing_almost_the_same_in_every_home() -> None:
    """The last layer of the policy is a hundred times smaller than the others."""
    learner = build("ppo", shaped(3), (1, 2, 3), hidden=[64, 64])
    obs = batch(shaped(3), (1, 2, 3), 0).obs

    assert learner.policy.mean(obs).abs().max() < 0.05
    assert learner.value(obs).std() > 0.1
