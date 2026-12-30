"""What the weights of the importance have to give, with and without a guess of the value behind them."""

from math import exp

import pytest
import torch
from torch import Generator, Tensor

from energypilot.contracts.learning import Trajectories
from energypilot.estimation._weekly import weekly_interval
from energypilot.estimation._weights import corrected, effective_sample, log_ratios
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
    without_the_second_step_up,
)

EITHER = pytest.mark.parametrize("normalized", [False, True])


def log_weights(data: Trajectories, up: tuple[float, float]) -> Tensor:
    """Those of whoever goes up with those probabilities."""
    return log_ratios(data, Choices(up), 0).cumsum(1)


def estimate(data: Trajectories, what: Tensor, *, normalized: bool, q: Tensor | None = None, v: Tensor | None = None) -> float:
    nothing = torch.zeros_like(what)
    weights = log_weights(data, EAGER)
    guess = (nothing if q is None else q, nothing if v is None else v)
    return weekly_interval(corrected(weights, what, *guess, data.week, normalized=normalized), data.week)[0]


@EITHER
def test_over_every_possible_window_the_importance_is_exact(*, normalized: bool) -> None:
    data = every_window()

    assert estimate(data, data.reward, normalized=normalized) == pytest.approx(VALUE)
    assert estimate(data, data.cost[..., 0], normalized=normalized) == pytest.approx(UPS)
    assert estimate(data, data.cost[..., 1], normalized=normalized) == pytest.approx(ROWS_IN_ONE)


def test_the_importance_has_no_bias_and_its_interval_holds() -> None:
    generator, values, inside = Generator().manual_seed(3), list[float](), 0
    for _ in range(200):
        data = some_windows(generator, weeks=10, each=20)
        nothing = torch.zeros_like(data.reward)
        said = corrected(log_weights(data, EAGER), data.reward, nothing, nothing, data.week, normalized=False)
        value, low, high = weekly_interval(said, data.week)
        values.append(value)
        inside += low < VALUE < high

    drawn = torch.tensor(values)
    assert abs(float(drawn.mean()) - VALUE) < 3 * float(drawn.std()) / 200**0.5
    assert 181 <= inside <= 199  # 190 on average, give or take three deviations of 200 tosses


@EITHER
def test_with_the_true_value_the_weights_may_be_wrong(*, normalized: bool) -> None:
    data = every_window()
    q, v = along(data, *true_value(lambda state, up: 3 * state - 2 * up))
    wrong = log_weights(data, (0.2, 0.7))

    said = corrected(wrong, data.reward, q, v, data.week, normalized=normalized)

    assert weekly_interval(said, data.week)[0] == pytest.approx(VALUE)


@EITHER
def test_with_the_true_weights_the_value_may_be_wrong(*, normalized: bool) -> None:
    data = every_window()
    # Any function of state and decision will do, as long as V is its mean over what the policy does.
    q = 5.0 + torch.randn(3, 2, 2, dtype=torch.float64, generator=Generator().manual_seed(0))
    likely = torch.tensor([[1 - up, up] for up in EAGER], dtype=torch.float64)
    q, v = along(data, q, (q * likely).sum(-1))

    assert estimate(data, data.reward, q=q, v=v, normalized=normalized) == pytest.approx(VALUE)


@EITHER
def test_the_true_value_leaves_no_noise_where_nothing_is_left_to_chance(*, normalized: bool) -> None:
    """Whoever goes up nine times out of ten from anywhere does it 2.7 times in three rows, whatever each window shows."""
    data, left = some_windows(Generator().manual_seed(1), weeks=4, each=5), torch.tensor([2.0, 1.0, 0.0])
    up = data.cost[..., 0]
    weights = log_weights(data, (0.9, 0.9))

    said = corrected(weights, up, up + 0.9 * left, (0.9 * (left + 1)).expand(20, 3), data.week, normalized=normalized)

    assert listed(said) == pytest.approx([2.7] * 20)


@pytest.mark.parametrize(("numbers", "shift"), [(1, 0.2), (2, 0.1), (5, 0.1)])
def test_the_effective_sample_of_a_shifted_normal_falls_as_the_formula_says(numbers: int, shift: float) -> None:
    n, rows, sigma = 40_000, 24, 0.05
    data = noise(n, rows, sigma, active=torch.ones(numbers))

    share = effective_sample(log_ratios(data, Normal((shift * sigma,) * numbers, sigma), 0).cumsum(1)) / n

    for row in range(rows):
        gone = numbers * (row + 1) * shift**2
        error = ((exp(4 * gone) - 1) / n) ** 0.5  # of the mean of the squared weights, which are log-normal
        assert float(share[row]) == pytest.approx(exp(-gone), rel=4 * error)


def test_what_the_policy_never_does_weighs_nothing() -> None:
    data = every_window()

    weights = log_weights(data, (1.0, 1.0))

    # Half of the 1,024 windows go up in the first row, half of those in the second one, and so on.
    assert listed(effective_sample(weights)) == pytest.approx([512, 256, 128])
    assert normalized_reward(data, weights) == pytest.approx(3 * (0.5 + 0.75 + 0.75) - 2 * 3, abs=1e-9)


def test_when_no_window_is_left_there_is_no_sample_and_the_guess_is_all_there_is() -> None:
    data = without_the_second_step_up()
    weights = log_weights(data, (1.0, 1.0))
    q, v = along(data, *true_value(lambda state, _: state, (1.0, 1.0)))

    said = corrected(weights, data.cost[..., 1], q, v, data.week, normalized=True)

    assert listed(effective_sample(weights)) == pytest.approx([256, 0, 0])
    assert weekly_interval(said, data.week)[0] == pytest.approx(0.5 + 0.75 + 0.75)  # rows in 1 of whoever always goes up


def test_a_week_with_more_windows_does_not_weigh_more() -> None:
    weight, what = torch.tensor([[1.0], [3.0], [2.0]]), torch.tensor([[1.0], [5.0], [7.0]])
    nothing, week = torch.zeros(3, 1), torch.tensor([0, 0, 1])

    said = corrected(weight.log(), what, nothing, nothing, week, normalized=True)

    # The first week gives (1 x 1 + 3 x 5) / 2 = 8 and the second one 2 x 7 = 14. The mean weight is 2 in both.
    assert weekly_interval(said, week)[0] == pytest.approx((8 + 14) / 2 / 2)


def test_the_weights_do_not_overflow() -> None:
    """A policy much surer than the record multiplies its density in every row."""
    data = every_window()
    weights = log_weights(data, EAGER)
    huge = weights + 1000 * torch.arange(1, 4)

    assert listed(effective_sample(huge)) == pytest.approx(listed(effective_sample(weights)))
    assert normalized_reward(data, huge) == pytest.approx(VALUE)


def normalized_reward(data: Trajectories, weights: Tensor) -> float:
    nothing = torch.zeros_like(data.reward)
    return weekly_interval(corrected(weights, data.reward, nothing, nothing, data.week, normalized=True), data.week)[0]


def test_the_density_is_that_of_the_network_that_is_asked_for() -> None:
    data = every_window()
    three = Choices((0.2, 0.7), EAGER, (0.5, 0.5))

    assert torch.equal(log_ratios(data, three, 1), log_ratios(data, Choices(EAGER), 0))
    assert not log_ratios(data, three, 2).any()  # the one that does the same as the record


def test_a_policy_without_that_network_is_an_error() -> None:
    with pytest.raises(ValueError, match="no network 3"):
        log_ratios(every_window(), Choices(EAGER, EAGER), 3)
