"""CQL: a problem of one state with its exact solution, the small problems and what each setting does."""

from math import log
from typing import Any

import numpy as np
import pytest
import torch
from scipy import integrate, optimize
from scipy.special import lambertw
from torch import Tensor

from tests.agents import probes
from tests.agents.lessons import batch, build, gap, shaped, teach, tempting, weights

ONE = shaped(2, features=1, actions=1)


def exact_values(reward: np.ndarray, conservatism: float) -> np.ndarray:
    """What CQL has to learn when the record has all the actions of the box in equal parts, given at the middle of each part.

    The derivative of its loss is zero where Q + conservatism · p = reward + conservatism / 2, and p is exp(Q) divided by its
    integral. For a given integral that is a Lambert function, and only one integral agrees with itself.
    """
    level = reward + conservatism / 2

    def values(integral: float) -> np.ndarray:
        return level - np.real(lambertw(conservatism / integral * np.exp(level)))

    def disagreement(integral: float) -> float:
        return 2 * float(np.exp(values(integral)).mean()) - integral

    return values(optimize.brentq(disagreement, 1e-3, 1e3))


def test_it_reaches_the_solution_of_a_problem_of_one_state() -> None:
    """Without conservatism the values are the rewards. With it, the best actions lose what the worst ones gain."""
    conservatism = [0.0, 3.0]
    options: dict[str, Any] = {"hidden": [32, 32], "conservatism": conservatism, "sampled_actions": 32, "entropy": 0.1}
    learner, finer = (build("cql", ONE, (1, 2), critic_rate=rate, **options) for rate in (3e-3, 2e-4))
    actions = probes.every_action(2, 64)
    lesson = probes.one_state(actions, 1 - 2 * (actions - 0.3).square())

    for _ in range(1500):
        learner.update(lesson)
    finer.load_state(learner.state())
    for _ in range(500):
        finer.update(lesson)

    paid = lesson.reward[1].double().numpy()
    exact = torch.tensor(exact_values(paid, conservatism[1]), dtype=torch.float32)
    assert (exact - lesson.reward[1]).abs().max() > 0.5  # both solutions are far from each other
    values = finer.critics(lesson.obs, lesson.action, lesson.active)[..., 0]
    torch.testing.assert_close(values[0], lesson.reward[:1].expand(2, -1), rtol=0, atol=1e-2)
    torch.testing.assert_close(values[1], exact.expand(2, -1), rtol=0, atol=1e-2)


def test_it_solves_the_small_problems() -> None:
    """The record has all the actions in equal parts, so to be conservative changes neither a constant nor the best action."""
    options: dict[str, Any] = {"hidden": [32, 32], "actor_rate": 3e-3, "critic_rate": 3e-3, "target_rate": 0.05}
    learner = build("cql", probes.SHAPE, probes.SEEDS, discount=probes.DISCOUNT, entropy=0.0, conservatism=1.0, **options)

    for turn in range(800):
        learner.update(probes.batch(turn))

    mean = learner.policy.mean(probes.SEEN)
    probes.check_values(learner.critics.worst(probes.SEEN, mean, torch.ones_like(mean))[..., 0], tolerance=0.05)
    probes.check_policy(mean, tolerance=0.05)


def test_the_value_of_any_action_counts_each_sample_by_its_density() -> None:
    """Logarithm of the integral of exp(Q) over the actions that have effect. The second one of this home has none."""
    learner = build("cql", shaped(1), (1,), sampled_actions=20_000)
    lesson = batch(shaped(1), (1,), 0, rows=2)
    lesson.active[0] = torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    found = learner._any_value(lesson)[0]

    def expected(critic: int, action: float) -> float:
        given = torch.tensor([[[action, 0.0]]])
        return learner.critics(lesson.obs[:, :1], given, lesson.active[:, :1])[0, critic, 0, 0].exp().item()

    for critic in range(2):
        exact = log(integrate.quad(lambda action, critic=critic: expected(critic, action), -1, 1, limit=30)[0])
        assert found[critic, 0].item() == pytest.approx(exact, abs=0.02)
    nothing = learner.critics(lesson.obs, lesson.action, lesson.active)[0, :, 1, 0]
    torch.testing.assert_close(found[:, 1], nothing)  # without actions there is a single value


def after_a_narrow_record(learner: Any) -> Tensor:
    """Values of the whole box, [2, critics, actions], after a record where only the actions around 0.5 appear.

    Before it, every action of the box was worth 1. In the record they go on being worth it, and the return is 0.5.
    """
    actions = probes.every_action(2, 64)
    first = build("cql", ONE, (1, 2), critic_rate=3e-3, conservatism=0.0)
    for _ in range(300):
        first.update(probes.one_state(actions, torch.ones_like(actions)))
    learner.load_state(first.state())
    for _ in range(500):
        learner.update(probes.one_state(0.5 + 0.1 * actions, torch.ones_like(actions), observed=0.5))
    everywhere = probes.one_state(actions, actions)
    return learner.critics(everywhere.obs, everywhere.action, everywhere.active)[..., 0]


def test_calibrated_no_value_goes_below_the_observed_return() -> None:
    options: dict[str, Any] = {"critic_rate": 1e-3, "sampled_actions": 16}
    usual, calibrated = (build("cql", ONE, (1, 2), calibrated=calibrated, **options) for calibrated in (False, True))

    assert after_a_narrow_record(usual).min() < -2
    assert after_a_narrow_record(calibrated).min() > 0.4


def test_calibrated_without_an_observed_return_it_is_the_usual_one() -> None:
    usual, calibrated = (build("cql", shaped(2), (1, 2), calibrated=calibrated) for calibrated in (False, True))

    for learner in (usual, calibrated):
        teach(learner, (1, 2), range(10))  # nobody knows the return of these lessons

    assert gap(weights(usual), weights(calibrated)) == 0.0


def test_a_large_price_drives_the_policy_away_from_the_cost() -> None:
    learner = build("cql", shaped(2, budgets=1), (1, 1), entropy=0.01, conservatism=0.5)
    learner.set_multipliers(torch.tensor([[0.0], [4.0]]))

    teach(learner, (1, 1), range(500), tempting)

    free, warned = learner.policy.mean(torch.zeros(2, 1, 4))[:, 0]
    assert free[0] > 0.5
    assert warned[0] < -0.5
    assert warned[1] > 0.0


@pytest.mark.parametrize("each", [1, 4])
def test_it_asks_for_the_value_of_so_many_actions_of_each_kind(each: int, monkeypatch: pytest.MonkeyPatch) -> None:
    learner = build("cql", shaped(2), (1, 2), sampled_actions=each)
    asked: list[int] = []
    look = learner.critics.forward

    def watched(obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        asked.append(action.shape[1])
        return look(obs, action, active)

    monkeypatch.setattr(learner.critics, "forward", watched)
    learner.update(batch(shaped(2), (1, 2), 0))

    assert sorted(asked) == [32, 32, 3 * each * 32]  # those of the record, those of the policy and the three kinds


def test_sac_goes_on_from_what_it_learned_without_interacting() -> None:
    learner, actor = build("cql", shaped(2), (1, 2)), build("sac", shaped(2), (7, 8))
    teach(learner, (1, 2), range(10))
    learned = {name: value for name, value in weights(learner).items() if name.startswith(("policy.", "critics.", "targets."))}

    actor.load_state(actor.state() | learned)

    lesson = batch(shaped(2), (1, 2), 0)
    assert torch.equal(actor.policy.mean(lesson.obs), learner.policy.mean(lesson.obs))
    asked = (lesson.obs, lesson.action, lesson.active)
    assert torch.equal(actor.critics.worst(*asked), learner.critics.worst(*asked))
