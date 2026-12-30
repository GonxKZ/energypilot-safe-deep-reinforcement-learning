"""An interval that counts calendar weeks, because the windows of the same week share weather and prices."""

import torch
from scipy.stats import t as student
from torch import Tensor


def weekly_interval(windows: Tensor, week: Tensor) -> tuple[float, float, float]:
    """Mean of the weekly means of ``windows`` [n] and the ends of its 95 % interval.

    There are about five weeks. Drawing them again would give intervals that are too narrow; the t of Student knows how few
    they are.
    """
    _, where, count = torch.unique(week, return_inverse=True, return_counts=True)
    if len(count) < 2:
        raise ValueError("the interval needs windows of at least two calendar weeks")
    means = torch.zeros(len(count), dtype=torch.float64, device=windows.device).index_add_(0, where, windows.double()) / count
    value = float(means.mean())
    half = float(student.ppf(0.975, len(count) - 1)) * float(means.std()) / len(count) ** 0.5
    return value, value - half, value + half
