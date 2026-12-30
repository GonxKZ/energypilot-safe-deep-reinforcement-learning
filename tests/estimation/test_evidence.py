"""What is gathered from a record: the fits, the density and the distance, for one policy or for many."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import fields, replace
from math import inf

import pytest
import torch
from torch import Generator, Tensor

from energypilot.contracts.learning import Trajectories
from energypilot.estimation._evidence import fit, gather
from energypilot.estimation._fits import units
from energypilot.estimation._reading import EvidenceSettings, NetworkSettings, RegressionSettings
from energypilot.estimation.doubly_robust import DoublyRobust
from energypilot.estimation.fitted_q import FittedQ
from energypilot.estimation.importance import Importance, WeightedSettings
from tests.estimation.problems import (
    EAGER,
    ROWS_IN_ONE,
    UPS,
    VALUE,
    Choices,
    Normal,
    along,
    every_window,
    listed,
    noise,
    some_windows,
    true_value,
)

DRAWN = RegressionSettings(functions=30)
LEARNED = NetworkSettings(steps=200, width=16, batch=64)
EITHER = pytest.mark.parametrize("how", [pytest.param(DRAWN, id="drawn"), pytest.param(LEARNED, id="learned")])
LAZY = Choices((0.2, 0.2))
COUNTED: Sequence[tuple[int | None, Callable[[float, float], float]]] = (
    (None, lambda state, up: 3 * state - 2 * up),
    (0, lambda _, up: up),
    (1, lambda state, _: state),
)
WRONG: Mapping[str, Callable[[Trajectories], Tensor]] = {
    "obs": lambda data: data.obs[:, :3],  # without the state after the last row
    "log_mu": lambda data: data.log_mu[:, :1],  # a density for only one row
    "week": lambda data: data.week[:-1],  # a window without its week
    "cost": lambda data: data.cost[..., 0],  # budgets without their axis
    "reward": lambda data: data.reward / 0,  # numbers that are not
}


def with_fit(how: NetworkSettings | RegressionSettings, seed: int = 0) -> WeightedSettings:
    return WeightedSettings(fit=how, rule_cost=0.5, seed=seed)


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def assert_the_true_values(data: Trajectories, settings: EvidenceSettings) -> None:
    lazy, eager = gather(data, [(LAZY, 0), (Choices(EAGER), 0)], settings)
    here = Trajectories(**{field.name: getattr(data, field.name).cpu() for field in fields(data)})

    for budget, of in COUNTED:
        q, v, wild = eager.fitted(budget)
        assert (len(q), wild) == (5, 0)
        true_q, true_v = along(here, *true_value(of))
        assert float((q.cpu() - true_q).abs().max()) < 0.05
        assert float((v.cpu() - true_v).mean(1).abs().max()) < 0.05  # in one window, a few draws of the policy are not enough
    assert float(lazy.fitted(0)[1][:, :, 0].mean()) == pytest.approx(0.6, abs=0.03)  # three rows, one time out of five each


@EITHER
def test_the_fits_find_the_true_value_of_every_row_and_policy(how: NetworkSettings | RegressionSettings) -> None:
    assert_the_true_values(every_window(), with_fit(how))
    assert torch.is_grad_enabled()  # a network needs the gradients only while it learns


@pytest.mark.gpu
@EITHER
def test_a_graphics_card_finds_the_same(how: NetworkSettings | RegressionSettings) -> None:
    data = every_window()
    there = Trajectories(**{field.name: getattr(data, field.name).cuda() for field in fields(data)})

    assert_the_true_values(there, with_fit(how))


def test_every_estimator_finds_what_the_policy_obtains_and_spends() -> None:
    data, settings = some_windows(Generator().manual_seed(8), weeks=10, each=200), with_fit(DRAWN)

    for estimator in (FittedQ(settings), Importance(settings), DoublyRobust(settings)):
        for budget, true in ((None, VALUE), (0, UPS), (1, ROWS_IN_ONE)):
            said = estimator.estimate(data, Choices(EAGER), 0, budget=budget)
            assert said.value == pytest.approx(true, abs=0.12)
            assert said.verdict == "reliable", said.reasons


def test_the_network_that_is_asked_for_is_the_one_that_is_estimated() -> None:
    data = every_window()
    three = Choices((0.1, 0.1), EAGER, (1.0, 1.0))

    values = [FittedQ(with_fit(DRAWN)).estimate(data, three, member, budget=0).value for member in range(3)]

    assert values == pytest.approx([0.3, UPS, 3.0], abs=0.03)  # how many times each one goes up


def test_the_networks_learn_the_functions_that_each_policy_needs() -> None:
    """The state is six numbers that never change, and every row gives the size of the action.

    A policy repeats one of the six. With two rows left, what is to come is the size of the recorded action and that of its
    number, and nobody can say it without having looked for that number.
    """
    random, numbers = Generator().manual_seed(0), (1, 4)
    obs = (2 * torch.rand(600, 1, 6, generator=random) - 1).expand(-1, 3, -1)
    action = 2 * torch.rand(600, 2, 1, generator=random) - 1
    data = Trajectories(
        obs=obs,
        action=action,
        active=torch.ones(600, 3, 1),
        reward=action[..., 0].abs(),
        cost=torch.zeros(600, 2, 0),
        log_mu=torch.zeros(600, 2),
        week=torch.arange(600) % 5,
    )

    def wrong(steps: int) -> list[float]:
        learned = NetworkSettings(steps=steps, width=16, batch=64, rate=3e-3, follows=0.1)
        fits = fit(data, [obs[None, ..., [number]] for number in numbers], EvidenceSettings(fits=2, fit=learned))
        true = [action[:, 0, 0].abs() + obs[:, 0, number].abs() for number in numbers]
        return [float((q[:, :, 0, 0] - total).square().mean().sqrt()) for (q, _), total in zip(fits, true, strict=True)]

    before, after = wrong(steps=20), wrong(steps=1000)

    assert min(before) > 0.15
    assert max(after) < 0.05


@EITHER
def test_what_is_proposed_for_a_number_without_effect_does_not_matter(how: NetworkSettings | RegressionSettings) -> None:
    data = noise(60, 4, 0.05, active=torch.tensor([1.0, 0.0]))  # a battery and the charger of a car that is away
    data = replace(data, reward=data.action[..., 0])
    elsewhere = replace(data, action=data.action + torch.tensor([0.0, 7.0]))
    policies = [(Normal((0.02, 0.0), 0.05), 0), (Normal((0.02, 7.0), 0.05), 0)]

    one, other = gather(data, policies, with_fit(how))
    again, _ = gather(elsewhere, policies, with_fit(how))

    for seen in (other, again):
        assert torch.allclose(seen.q, one.q)
        assert torch.allclose(seen.v, one.v)
        assert (seen.outside, seen.distance) == (one.outside, one.distance)


@EITHER
def test_a_policy_is_worth_the_same_alone_and_in_company(how: NetworkSettings | RegressionSettings) -> None:
    data = some_windows(Generator().manual_seed(9), weeks=5, each=40)
    eager = Choices(EAGER)

    (alone,) = gather(data, [(eager, 0)], with_fit(how))
    company = gather(data, [(LAZY, 0), (eager, 0)], with_fit(how))[1]

    assert torch.allclose(alone.q, company.q, atol=1e-3)
    assert torch.allclose(alone.v, company.v, atol=1e-3)
    assert (alone.outside, alone.distance) == (company.outside, company.distance)


@EITHER
def test_the_seed_decides_the_fits(how: NetworkSettings | RegressionSettings) -> None:
    data = some_windows(Generator().manual_seed(9), weeks=5, each=40)

    first, again, other = (gather(data, [(Choices(EAGER), 0)], with_fit(how, seed))[0].q for seed in (1, 1, 2))

    assert torch.equal(first, again)
    assert not torch.allclose(first, other, atol=1e-6)
    assert not torch.allclose(first[0], first[1], atol=1e-6)  # each of the five starts from its own


def test_a_number_that_hardly_moves_in_the_record_does_not_become_huge() -> None:
    _, spread = units(torch.tensor([[0.0, 1.0], [0.001, -1.0]]))

    assert listed(spread) == pytest.approx([0.05, 2**0.5])


def test_what_the_policy_does_is_compared_in_the_state_where_it_does_it() -> None:
    """The state changes in every row, and the record always does what the state says."""
    obs = torch.tensor([1.0, -1.0] * 100)[:, None, None] * torch.tensor([1.0, -1.0])[:, None]
    data = Trajectories(
        obs=obs,
        action=obs[:, :1],
        active=torch.ones(200, 2, 1),
        reward=torch.zeros(200, 1),
        cost=torch.zeros(200, 1, 0),
        log_mu=torch.zeros(200, 1),
        week=torch.arange(200) % 5,
    )

    same, opposite = gather(data, [(Choices((0.0, 1.0)), 0), (Choices((1.0, 0.0)), 0)], with_fit(DRAWN))

    assert (same.outside, same.distance) == (0.0, 1.0)
    assert (opposite.outside, opposite.distance) == (1.0, inf)


def test_a_policy_far_from_the_record_is_not_answered() -> None:
    """Whoever proposes twenty deviations away asks the fits for something that the record says nothing about."""
    data, estimator = noise(200, 24, 0.05, active=torch.ones(1)), FittedQ(EvidenceSettings(fit=DRAWN))
    data = replace(data, reward=data.reward + data.action[..., 0])

    near = estimator.estimate(data, Normal((0.01,), 0.05), 0)
    far = estimator.estimate(data, Normal((1.0,), 0.05), 0)

    assert near.verdict == "reliable", near.reasons
    assert near.value == pytest.approx(24 * (-1 + 0.01), abs=0.2)
    assert far.verdict == "no reliable estimate"
    assert far.signals["outside"] == 1.0
    assert far.signals["distance"] > 5


@pytest.mark.parametrize("field", WRONG)
def test_a_record_that_does_not_fit_together_is_an_error(field: str) -> None:
    data = every_window()

    with pytest.raises(ValueError, match=field):
        gather(replace(data, **{field: WRONG[field](data)}), [(Choices(EAGER), 0)], with_fit(DRAWN))
