"""SAC: the same steps as Stable-Baselines3, the small problems whose answer is known and what each setting does."""

from dataclasses import replace
from typing import Any

import pytest
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from torch import Tensor

from energypilot.agents._noise import Noise
from energypilot.contracts.learning import Batch
from tests.agents import baselines, probes
from tests.agents.lessons import CPU, Draw, batch, build, gap, shaped, teach, tempting, weights

ROWS, STEPS = 256, 3


def their_weights(model: Any) -> dict[str, Tensor]:
    """The last layer of their policy is split in two, and each critic is a network of its own."""
    policy = baselines.as_ours([baselines.layers(model.actor.latent_pi, [model.actor.mu])], "policy.net.")
    deviation = baselines.as_ours([baselines.layers([model.actor.log_std])], "")
    for part in ("weight", "bias"):
        policy[f"policy.net.4.{part}"] = torch.cat([policy[f"policy.net.4.{part}"], deviation[f"0.{part}"]], -1)
    pairs = {"critics": model.critic, "targets": model.critic_target}
    judges = {
        name: value
        for part, pair in pairs.items()
        for name, value in baselines.as_ours([baselines.layers(q) for q in pair.q_networks], f"{part}.nets.reward.").items()
    }
    return policy | judges


def test_after_three_steps_it_weighs_the_same_as_the_one_of_stable_baselines(monkeypatch: pytest.MonkeyPatch) -> None:
    nets = {"net_arch": [64, 64]}
    model = baselines.theirs(SAC, 1, learning_rate=1e-3, gamma=0.98, tau=0.01, buffer_size=ROWS, policy_kwargs=nets)
    shape = shaped(1, features=baselines.FEATURES, actions=baselines.ACTIONS)
    rates: dict[str, Any] = {"actor_rate": 1e-3, "critic_rate": 1e-3, "target_rate": 0.01}
    ours = build("sac", shape, (0,), hidden=[64, 64], discount=0.98, **rates)
    start = {name: value.clone() for name, value in their_weights(model).items()}
    ours.load_state(ours.state() | start)

    lessons: list[Batch] = []
    for turn in range(STEPS):
        draw = Draw((0,), turn)
        everything = torch.ones(1, ROWS, baselines.ACTIONS)
        lessons.append(
            Batch(
                obs=draw.normal(ROWS, baselines.FEATURES),
                action=draw.uniform(ROWS, baselines.ACTIONS, low=-1.0),
                active=everything,
                reward=draw.normal(ROWS),
                cost=torch.zeros(1, ROWS, 0),
                next_obs=draw.normal(ROWS, baselines.FEATURES),
                next_active=everything,
                terminal=draw.uniform(ROWS).lt(0.1).float(),
                observed=torch.zeros(1, ROWS),
            )
        )
    # Theirs takes the same lots and the same noise: the one of the policy here and the one of the policy in the next row.
    twin = Noise((0,), CPU)
    noise = [twin.normal(ROWS, baselines.ACTIONS)[0] for _ in range(2 * STEPS)]

    def next_noise(*_: object, **__: object) -> Tensor:
        return noise.pop(0)

    monkeypatch.setattr("torch.distributions.normal._standard_normal", next_noise)
    lots = [
        ReplayBufferSamples(
            observations=lesson.obs[0],
            actions=lesson.action[0],
            next_observations=lesson.next_obs[0],
            dones=lesson.terminal[0, :, None],
            rewards=lesson.reward[0, :, None],
        )
        for lesson in lessons
    ]

    def next_lot(*_: object, **__: object) -> ReplayBufferSamples:
        return lots.pop(0)

    monkeypatch.setattr(model.replay_buffer, "sample", next_lot)

    model.train(gradient_steps=STEPS, batch_size=ROWS)
    for lesson in lessons:
        ours.update(lesson)

    assert (lots, noise) == ([], [])
    assert gap(their_weights(model), weights(ours)) < 5e-5  # they add 1e-6 inside the logarithm of the density
    assert gap(start, weights(ours)) > 2e-3
    assert ours.state()["entropy.log_worth"].item() == pytest.approx(model.log_ent_coef.item(), abs=1e-6)


def test_it_solves_the_small_problems() -> None:
    """Without paying for the entropy, because it would be added to the values that are known."""
    options: dict[str, Any] = {"hidden": [32, 32], "actor_rate": 3e-3, "critic_rate": 3e-3, "target_rate": 0.05}
    learner = build("sac", probes.SHAPE, probes.SEEDS, discount=probes.DISCOUNT, entropy=0.0, **options)

    for turn in range(600):
        learner.update(probes.batch(turn))

    mean = learner.policy.mean(probes.SEEN)
    probes.check_values(learner.critics.worst(probes.SEEN, mean, torch.ones_like(mean))[..., 0], tolerance=0.05)
    probes.check_policy(mean, tolerance=0.05)


def test_a_large_price_drives_the_policy_away_from_the_cost() -> None:
    learner = build("sac", shaped(2, budgets=1), (1, 1), entropy=0.01)
    learner.set_multipliers(torch.tensor([[0.0], [4.0]]))

    teach(learner, (1, 1), range(500), tempting)

    free, warned = learner.policy.mean(torch.zeros(2, 1, 4))[:, 0]
    assert free.min() > 0.5
    assert warned[0] < -0.5
    assert warned[1] > 0.5


def test_the_automatic_entropy_looks_for_one_unit_less_per_active_action() -> None:
    """With a deviation of 0.06 an action has an entropy of -1.4, less than what is wanted, and with 0.12, of -0.7."""
    seeds, active = (1, 2, 3, 4), torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.0]])
    learner = build("sac", shaped(4), seeds)
    state = learner.state()
    state["policy.net.4.weight"].zero_()
    state["policy.net.4.bias"][..., :2] = 0.0
    state["policy.net.4.bias"][..., 2:] = torch.tensor([0.06, 0.06, 0.12, 0.12]).log().view(4, 1, 1)
    learner.load_state(state)

    told = learner.update(replace(batch(shaped(4), seeds, 0, rows=500), active=active[:, None].expand(-1, 500, -1)))

    torch.testing.assert_close(told["entropy"], torch.tensor([-2.8, -1.4, -1.4, -0.7]), rtol=0, atol=0.15)
    worth = learner.state()["entropy.log_worth"].flatten()  # it started at 0
    assert torch.equal(worth > 0, torch.tensor([True, True, False, False]))


def test_a_fixed_entropy_keeps_what_it_is_worth() -> None:
    learner = build("sac", shaped(2), (1, 1), entropy=[0.0, 0.5])

    told = teach(learner, (1, 1), range(200))

    assert torch.equal(told["entropy_worth"], torch.tensor([0.0, 0.5]))
    assert told["entropy"][1] > told["entropy"][0] + 0.3
    assert not any(name.startswith("entropy.") for name in learner.state())


def test_its_diagnostics_have_names() -> None:
    told = teach(build("sac", shaped(2), (1, 2)), (1, 2), range(1))

    assert set(told) == {"critic_loss", "actor_loss", "value", "entropy", "entropy_worth"}
