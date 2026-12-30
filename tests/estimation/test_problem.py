"""The small problem of the exam: a battery, a day of prices and rules whose true value can be computed."""

import numpy as np
import pytest
import torch
from torch import Generator, Tensor

from energypilot.contracts.learning import Policy
from energypilot.estimation._problem import POLICIES, Habit, Series, draw_series, draw_start, move, play
from tests.estimation.problems import listed


def one(value: float) -> Tensor:
    return torch.tensor([value], dtype=torch.float64)


@pytest.mark.parametrize(
    ("charge", "asked_kw", "meter_kw", "left"),
    [
        pytest.param(0.5, 4.0, 4.0, 0.975, id="charges and loses 5 %"),
        pytest.param(0.5, -2.0, -2.0, 0.5 - 2 / 0.95 / 8, id="gives and loses 5 %"),
        pytest.param(0.9, 4.0, 0.8 / 0.95, 1.0, id="only takes what fits"),
        pytest.param(0.1, -4.0, -0.8 * 0.95, 0.0, id="only gives what it has"),
        pytest.param(0.3, 0.0, 0.0, 0.3, id="does nothing"),
    ],
)
def test_the_battery_does_what_it_can(charge: float, asked_kw: float, meter_kw: float, left: float) -> None:
    meter, after = move(one(charge), one(asked_kw))

    assert (float(meter), float(after)) == (pytest.approx(meter_kw), pytest.approx(left))


def test_a_battery_that_is_worse_than_expected_gives_less() -> None:
    meter, after = move(one(0.1), one(-4.0), capacity_kwh=6.8, efficiency=0.88)

    assert (float(meter), float(after)) == (pytest.approx(-0.68 * 0.88), 0.0)


def night(price: float, net_kw: float, hour: int = 19, rows: int = 2) -> Series:
    """The same hour in every row."""
    still, outlook = torch.ones(1, rows + 1, dtype=torch.float64), torch.zeros(1, rows + 1, 48)
    return Series(hour=(hour * still).long(), price=price * still, net_kw=net_kw * still, sun=0.5 * still, outlook=outlook)


def test_the_reward_is_the_bill_and_the_wear() -> None:
    """Two hours at 0.30 with a demand of 1.5 kW, and a battery that keeps 2.1 kWh for the first one and nothing after."""
    done = play(night(price=0.30, net_kw=1.5), one(0.2625), Habit("rule"), Generator())

    first = -(-0.04 * 0.495 + 0.012 * 1.995)  # it gives 1.995 kW, sells 0.495 at 0.04 and pays the wear
    assert listed(done.reward[0]) == pytest.approx([first, -0.30 * 1.5])
    assert listed(done.cost[0, :, 0]) == [0.0, 0.0]


def test_the_budget_is_what_is_bought_above_three_kilowatts() -> None:
    done = play(night(price=0.05, net_kw=1.5, hour=2), one(0.0), Habit("cheap-hours"), Generator())

    assert listed(done.cost[0, :, 0]) == pytest.approx([1.5 + 2 - 3] * 2)


def test_the_window_can_be_read_again_from_what_was_written_down() -> None:
    random = np.random.default_rng(2)

    done = play(draw_series(random, 14, 24), draw_start(random, 14), Habit("rule", 0.5), Generator().manual_seed(2))

    assert [tuple(tensor.shape) for tensor in (done.obs, done.action, done.active)] == [(14, 25, 56), (14, 24, 1), (14, 25, 1)]
    assert listed(done.week) == [0] * 7 + [1] * 7
    charge, price, net = (done.obs[..., column].double() for column in range(3))
    meter, after = move(charge[:, :-1], 4 * done.action[..., 0].double())
    bought = net[:, :-1] + meter
    paid = price[:, :-1] * bought.clamp(min=0) - 0.04 * (-bought).clamp(min=0) + 0.012 * meter.abs()
    assert torch.allclose(after, charge[:, 1:], atol=1e-6)
    assert torch.allclose(-paid, done.reward.double(), atol=1e-6)


def test_the_observation_brings_the_prices_of_a_day_and_a_forecast_that_fails_more_the_further_it_looks() -> None:
    random = np.random.default_rng(3)
    series = draw_series(random, 3000, 48)
    seen = play(series, draw_start(random, 3000), Habit("idle"), Generator()).obs[:, :25]

    prices, forecast = seen[..., 8:32], seen[..., 32:]
    wrong = torch.stack([forecast[:, :, k] - series.net_kw[:, 1 + k : 26 + k] for k in range(24)], -1)

    assert all(torch.equal(prices[:, :, k], series.price[:, 1 + k : 26 + k].float()) for k in range(24))
    assert abs(float(wrong.mean())) < 0.01
    assert [float(wrong[..., k].std()) for k in (0, 5, 23)] == pytest.approx([0.078, 0.190, 0.381], rel=0.05)
    assert float(torch.corrcoef(wrong[:, 0, [11, 23]].T)[0, 1]) == pytest.approx(0.84, abs=0.03)


def test_a_habit_does_what_its_density_says() -> None:
    random = np.random.default_rng(4)

    done = play(draw_series(random, 2000, 24), draw_start(random, 2000), Habit("rule", 0.2), Generator().manual_seed(4))

    usual = done.log_mu.exp() > 0.5
    assert float(usual.double().mean()) == pytest.approx(0.84, abs=0.01)
    assert sorted(set(listed(done.log_mu.exp().flatten()))) == pytest.approx([0.04, 0.84])
    habit, obs, active = Habit("rule", 0.2), done.obs[None, :, :-1].flatten(1, 2), done.active[None, :, :-1].flatten(1, 2)
    assert torch.allclose(habit.log_prob(obs, done.action.flatten(0, 1)[None], active)[0], done.log_mu.flatten())
    everything = [
        habit.log_prob(obs, torch.full_like(done.action, power).flatten(0, 1)[None], active) for power in (-1, -0.5, 0, 0.5, 1)
    ]
    assert torch.allclose(torch.stack(everything).exp().sum(0), torch.ones(()))


@pytest.mark.parametrize("name", POLICIES)
def test_without_noise_a_rule_only_does_its_mean(name: str) -> None:
    random = np.random.default_rng(6)
    done = play(draw_series(random, 50, 24), draw_start(random, 50), Habit(name), Generator().manual_seed(6))
    obs, active = done.obs[:, :-1].flatten(0, 1)[None], done.active[:, :-1].flatten(0, 1)[None]

    if name == "random":
        assert set(listed(done.action.flatten())) == {-1.0, -0.5, 0.0, 0.5, 1.0}
        assert torch.allclose(done.log_mu.exp(), torch.tensor(0.2))
    else:
        assert torch.equal(Habit(name).mean(obs)[0], done.action.flatten(0, 1))
        assert not done.log_mu.any()
        assert Habit(name).log_prob(obs, 0.25 + 0 * obs[..., :1], active).isneginf().all()  # a power that nobody can ask for


def test_the_rules_are_those_of_the_report() -> None:
    """One hour of each: charge, price, demand less sun, how clear the day is and the hour."""

    def power(name: str, charge: float, price: float, net_kw: float, hour: int) -> float:
        angle = 2 * torch.pi * torch.tensor(float(hour)) / 24
        clock = [angle.sin(), angle.cos(), (2 * angle).sin(), (2 * angle).cos()]
        return 4 * float(Habit(name).mean(torch.tensor([[[charge, price, net_kw, 0.5, *clock]]])))

    assert [power("rule", 0.5, 0.15, net, 12) for net in (-3.0, -2.0, 0.5)] == [4, 2, 0]
    assert [power("rule", 0.5, 0.29, net, 20) for net in (2.0, 0.5)] == [-2, 0]
    assert [power("cheap-hours", 0.5, 0.1, 0.5, hour) for hour in (2, 4, 18, 21, 22)] == [2, 0, -2, -2, 0]
    assert [power("threshold", 0.5, price, 0.5, 12) for price in (0.11, 0.2, 0.25)] == [2, 0, -2]
    assert [power("low-threshold", 0.5, price, 0.5, 12) for price in (0.09, 0.15, 0.18)] == [2, 0, -2]
    assert [power("follow", 0.5, 0.2, net, 12) for net in (3.5, 1.5, 0.3, -2.4)] == [-4, -2, 0, 2]
    assert [power("backwards", 0.5, 0.2, 0.5, hour) for hour in (3, 12, 18)] == [-2, 0, 4]
    assert power("idle", 0.5, 0.2, 3.0, 19) == 0


_contract: type[Policy] = Habit
