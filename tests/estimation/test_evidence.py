"""What is gathered from a record: the fits, the density and the distance, for one policy or for many."""

from collections.abc import Callable, Iterator
from dataclasses import fields, replace

import pytest
import torch
from torch import Generator

from energypilot.contracts.learning import Trajectories
from energypilot.estimation._evidence import gather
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
    noise,
    some_windows,
    true_value,
)

DRAWN = RegressionSettings(functions=30)
LEARNED = NetworkSettings(steps=200, width=16, batch=64)
EITHER = pytest.mark.parametrize("fit", [pytest.param(DRAWN, id="drawn"), pytest.param(LEARNED, id="learned")])
LAZY = Choices((0.2, 0.2))


def with_fit(fit: NetworkSettings | RegressionSettings, seed: int = 0) -> WeightedSettings:
    return WeightedSettings(fit=fit, rule_cost=0.5, seed=seed)


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def assert_the_true_values(data: Trajectories, settings: EvidenceSettings) -> None:
    lazy, eager = gather(data, [(LAZY, 0), (Choices(EAGER), 0)], settings)
    here = Trajectories(**{field.name: getattr(data, field.name).cpu() for field in fields(data)})

    for budget, of in ((None, lambda state, up: 3 * state - 2 * up), (0, lambda _, up: up), (1, lambda state, _: state)):
        q, v, wild = eager.fitted(budget)
        assert (len(q), wild) == (5, 0)
        true_q, true_v = along(here, *true_value(of))
        assert float((q.cpu() - true_q).abs().max()) < 0.05
        assert float((v.cpu() - true_v).mean(1).abs().max()) < 0.05  # in one window, a few draws of the policy are not enough
    assert float(lazy.fitted(0)[1][:, :, 0].mean()) == pytest.approx(0.6, abs=0.03)  # three rows, one time out of five each


@EITHER
def test_the_fits_find_the_true_value_of_every_row_and_policy(fit: NetworkSettings | RegressionSettings) -> None:
    assert_the_true_values(every_window(), with_fit(fit))
    assert torch.is_grad_enabled()  # a network needs the gradients only while it learns


@pytest.mark.gpu
@EITHER
def test_a_graphics_card_finds_the_same(fit: NetworkSettings | RegressionSettings) -> None:
    data = every_window()
    there = Trajectories(**{field.name: getattr(data, field.name).cuda() for field in fields(data)})

    assert_the_true_values(there, with_fit(fit))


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


@EITHER
def test_a_policy_is_worth_the_same_alone_and_in_company(fit: NetworkSettings | RegressionSettings) -> None:
    data = some_windows(Generator().manual_seed(9), weeks=5, each=40)
    eager = Choices(EAGER)

    (alone,) = gather(data, [(eager, 0)], with_fit(fit))
    company = gather(data, [(LAZY, 0), (eager, 0)], with_fit(fit))[1]

    assert torch.allclose(alone.q, company.q, atol=1e-3)
    assert torch.allclose(alone.v, company.v, atol=1e-3)
    assert (alone.outside, alone.distance) == (company.outside, company.distance)


@EITHER
def test_the_seed_decides_the_fits(fit: NetworkSettings | RegressionSettings) -> None:
    data = some_windows(Generator().manual_seed(9), weeks=5, each=40)

    first, again, other = (gather(data, [(Choices(EAGER), 0)], with_fit(fit, seed))[0].q for seed in (1, 1, 2))

    assert torch.equal(first, again)
    assert not torch.allclose(first, other, atol=1e-6)
    assert not torch.allclose(first[0], first[1], atol=1e-6)  # each of the five starts from its own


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


@pytest.mark.parametrize(
    ("field", "wrong", "told"),
    [
        pytest.param("obs", lambda data: data.obs[:, :3], "obs", id="without the state after the last row"),
        pytest.param("log_mu", lambda data: data.log_mu[:, :1], "log_mu", id="a density for only one row"),
        pytest.param("week", lambda data: data.week[:-1], "week", id="a window without its week"),
        pytest.param("cost", lambda data: data.cost[..., 0], "cost", id="budgets without their axis"),
        pytest.param("reward", lambda data: data.reward / 0, "reward", id="numbers that are not"),
    ],
)
def test_a_record_that_does_not_fit_together_is_an_error(
    field: str, wrong: Callable[[Trajectories], torch.Tensor], told: str
) -> None:
    data = every_window()

    with pytest.raises(ValueError, match=told):
        gather(replace(data, **{field: wrong(data)}), [(Choices(EAGER), 0)], with_fit(DRAWN))
