"""An interval that counts calendar weeks, because the windows of the same week share weather and prices."""

from typing import cast

import torch
from scipy.stats import t as student
from torch import Tensor


def weeks_of(week: Tensor) -> tuple[Tensor, Tensor]:
    """Which calendar week every window belongs to, counted from zero, and how many windows each of them has."""
    found = torch.unique(week, return_inverse=True, return_counts=True)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return cast("tuple[Tensor, Tensor, Tensor]", found)[1:]


def weekly_interval(windows: Tensor, week: Tensor) -> tuple[float, float, float]:
    """Mean of the weekly means of ``windows`` [n] and the ends of its 95 % interval.

    There are about five weeks. Drawing them again would give intervals that are too narrow; the t of Student knows how few
    they are.
    """
    where, count = weeks_of(week)
    if len(count) < 2:
        raise ValueError("the interval needs windows of at least two calendar weeks")
    means = torch.zeros(len(count), dtype=torch.float64, device=windows.device).index_add_(0, where, windows.double()) / count
    value = float(means.mean())
    half = float(student.ppf(0.975, len(count) - 1)) * float(means.std()) / len(count) ** 0.5
    return value, value - half, value + half
