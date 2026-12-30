"""The interval counts calendar weeks, not windows: those of the same week share weather and prices."""

import pytest
import torch
from torch import Generator, Tensor

from energypilot.estimation._weekly import weekly_interval


def test_the_interval_is_the_t_of_the_weekly_means() -> None:
    windows = torch.tensor([1.0, 5.0, 9.0, 3.0, 7.0, 11.0])
    week = torch.tensor([40, 41, 42, 40, 41, 42])

    # Means 2, 6 and 10, with a deviation of 4. The t of two degrees of freedom leaves 2.5 % above 4.302653.
    assert weekly_interval(windows, week) == pytest.approx((6.0, 6 - 4.302653 * 4 / 3**0.5, 6 + 4.302653 * 4 / 3**0.5))


def test_a_week_with_more_windows_does_not_count_more() -> None:
    value, *_ = weekly_interval(torch.tensor([1.0, 1.0, 1.0, 5.0]), torch.tensor([0, 0, 0, 1]))

    assert value == pytest.approx(3.0)


def test_a_single_week_has_no_interval() -> None:
    with pytest.raises(ValueError, match="at least two calendar weeks"):
        weekly_interval(torch.tensor([1.0, 2.0]), torch.tensor([7, 7]))


def drawn_weeks(generator: Generator, weeks: int, homes: int) -> tuple[Tensor, Tensor]:
    """Windows of mean 10 that differ more between weeks than between the homes of the same one."""
    week = torch.arange(weeks).repeat_interleave(homes)
    weather = 2.0 * torch.randn(weeks, generator=generator)
    return 10 + weather[week] + torch.randn(weeks * homes, generator=generator), week


def test_with_five_weeks_it_contains_the_mean_as_often_as_it_says() -> None:
    generator = Generator().manual_seed(5)
    by_week, by_window = 0, 0
    for _ in range(1000):
        windows, week = drawn_weeks(generator, weeks=5, homes=28)
        _, low, high = weekly_interval(windows, week)
        by_week += low < 10 < high
        _, low, high = weekly_interval(windows, torch.arange(len(windows)))
        by_window += low < 10 < high

    assert 920 <= by_week <= 980
    assert by_window < 500  # what would happen if every window counted as one
