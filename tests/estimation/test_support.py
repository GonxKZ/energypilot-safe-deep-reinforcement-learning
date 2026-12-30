"""How far a policy goes from what the record shows."""

from dataclasses import replace
from math import inf, isnan

import pytest
import torch
from scipy.stats import chi2, ncx2
from torch import Generator

from energypilot.contracts.learning import Trajectories
from energypilot.estimation._support import neighbour_distance, share_outside
from energypilot.estimation._weights import log_ratios
from tests.estimation.problems import Normal, every_window, noise

SIGMA = 0.05
ONE, BOTH = torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0])


@pytest.mark.parametrize(
    ("center", "width", "share"),
    [
        pytest.param(0, 1, 0.010, id="the same control"),
        pytest.param(1, 1, 0.058, id="one deviation away"),
        pytest.param(2, 1, 0.282, id="two deviations away"),
        pytest.param(3, 1, 0.664, id="three deviations away"),
        pytest.param(20, 1, 1.000, id="nowhere near"),
        pytest.param(0, 3, 0.391, id="around the same, with three times the noise"),
    ],
)
def test_the_share_outside_is_what_falls_where_the_record_hardly_ever_goes(center: float, width: float, share: float) -> None:
    """99 % of the record stays within 2.576 deviations. The rest comes from the tables of the normal distribution."""
    data = noise(40_000, 1, SIGMA, active=torch.ones(1))

    told = share_outside(data, log_ratios(data, Normal((center * SIGMA,), width * SIGMA), 0))

    assert told == pytest.approx(share, abs=0.03)


def joined(first: Trajectories, second: Trajectories) -> Trajectories:
    fields = Trajectories.__dataclass_fields__
    return Trajectories(**{name: torch.cat([getattr(first, name), getattr(second, name)]) for name in fields})


def test_a_density_is_only_compared_with_those_of_as_many_numbers() -> None:
    """The charger of an absent car has no density. Two numbers with noise 0.05 have one 20 times higher than a single one."""
    data = joined(noise(20_000, 1, SIGMA, active=ONE), noise(20_000, 1, SIGMA, active=BOTH))
    car = Normal((0.0, 3 * SIGMA), SIGMA)  # the same battery, and the car three deviations away

    with_car = ncx2.sf(chi2.ppf(0.99, 2), 2, 3**2)

    assert share_outside(data, log_ratios(data, car, 0)) == pytest.approx((0.01 + with_car) / 2, abs=0.03)


def test_actions_that_are_all_as_likely_are_inside() -> None:
    """A rule that chooses at random among five powers one time out of five gives each of them at least 0.04."""
    data = noise(1000, 1, SIGMA, active=torch.ones(1))

    assert share_outside(replace(data, log_mu=torch.full((1000, 1), -3.2)), torch.zeros(1000, 1)) == 0.0


def test_without_density_nobody_knows_what_is_outside() -> None:
    data = noise(100, 1, SIGMA, active=torch.ones(1))
    data.log_mu[3] = torch.nan  # one action of a control that has none

    assert isnan(share_outside(data, log_ratios(data, Normal((0.0,), SIGMA), 0)))


def on_a_line(step: float) -> Trajectories:
    """101 windows of one row whose actions are ``step`` apart."""
    n = 101
    return Trajectories(
        obs=torch.zeros(n, 2, 1),
        action=step * torch.arange(-50, 51)[:, None, None],
        active=torch.ones(n, 2, 1),
        reward=torch.zeros(n, 1),
        cost=torch.zeros(n, 1, 0),
        log_mu=torch.zeros(n, 1),
        week=torch.zeros(n, dtype=torch.long),
    )


def test_the_distance_is_to_the_fifth_neighbour_and_in_units_of_the_record() -> None:
    data = on_a_line(0.01)

    # Inside a line, the neighbours are 1, 1, 2, 2, 3 and 3 steps away, so the fifth is at 3. Half a step to the side they
    # are at 0.5, 0.5, 1.5, 1.5, 2.5 and 2.5, but the first of them is the row that the proposal comes from. And 1,000 steps
    # to the right, the one of the middle is at 950 from the end of the line and at 954 from the fifth.
    assert neighbour_distance(data, data.action) == pytest.approx(1.0)
    assert neighbour_distance(data, data.action + 0.005) == pytest.approx(2.5 / 3, rel=1e-3)
    assert neighbour_distance(data, data.action + 10) == pytest.approx(954 / 3, rel=1e-3)


def test_where_the_record_repeats_itself_only_the_same_is_near() -> None:
    data = every_window()  # two states and two decisions, hundreds of times each

    assert neighbour_distance(data, data.action) == 1.0
    assert neighbour_distance(data, -data.action) == 1.0
    assert neighbour_distance(data, data.action + 1) == inf


def test_the_distance_does_not_look_at_the_numbers_without_effect() -> None:
    data = noise(500, 2, SIGMA, active=ONE)
    elsewhere = data.action + torch.tensor([0.0, 9.0])

    assert neighbour_distance(data, elsewhere) == pytest.approx(neighbour_distance(data, data.action))


def test_a_long_record_is_measured_in_some_of_its_rows_and_each_number_in_its_own_units() -> None:
    data = noise(3000, 4, SIGMA, active=torch.ones(2))
    data = replace(data, obs=1000 * torch.randn(3000, 5, 1, generator=Generator().manual_seed(0)))

    near = neighbour_distance(data, Normal((0.0, 0.0), SIGMA).sample(data.obs[:, 1:], data.active[:, 1:])[0], rows=500)
    far = neighbour_distance(data, data.action + 1.0, rows=500)

    assert near == pytest.approx(1.0, abs=0.15)
    assert far > 30
