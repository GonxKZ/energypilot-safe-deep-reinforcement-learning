"""A battery during one day: the smallest problem of energy whose best answer is known.

Two numbers make a day different from another, the level of its prices and how clear its sky is, and the policy sees both. So
the linear program that knows the whole day knows nothing that the policy does not, and what separates them is what the policy
has not learned. The profiles are invented, with the usual shape of a home that has solar panels and pays more in the evening.
"""

from collections.abc import Callable
from functools import cache
from math import cos, pi, sin
from typing import Self

import numpy as np
import torch
from scipy.optimize import linprog
from torch import Generator, Tensor

type Policy = Callable[[Tensor], Tensor]

CPU = torch.device("cpu")
HOURS, FEATURES = 24, 6
CAPACITY_KWH, POWER_KW, EFFICIENCY, WEAR = 6.4, 3.0, 0.95, 0.002
PRICE = (0.10, 0.10, 0.09, 0.09, 0.09, 0.10, 0.14, 0.20, 0.24, 0.20, 0.16, 0.12,
         0.10, 0.09, 0.09, 0.12, 0.18, 0.26, 0.32, 0.34, 0.28, 0.20, 0.15, 0.12)  # fmt: skip
DEMAND_KW = (0.4, 0.4, 0.3, 0.3, 0.3, 0.4, 0.8, 1.2, 1.0, 0.7, 0.6, 0.6,
             0.7, 0.6, 0.6, 0.7, 1.0, 1.6, 2.0, 2.0, 1.6, 1.2, 0.8, 0.5)  # fmt: skip
SUN_KW = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.5, 1.1, 1.7, 2.1, 2.4,
          2.4, 2.1, 1.6, 1.0, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # fmt: skip


class Days:
    """Days that go on together, [S, N], each with its own charge at the start, prices and sky. What is exported is not paid."""

    def __init__(self, charge: Tensor, price: Tensor, sky: Tensor) -> None:
        self.hour, self.charge, self._price, self._sky = 0, charge, price, sky

    @classmethod
    def drawn(cls, members: int, count: int, noise: Generator) -> Self:
        drawn = torch.rand(3, members, count, generator=noise, device=noise.device)
        return cls(drawn[0], 0.6 + 0.8 * drawn[1], 0.2 + drawn[2])

    def obs(self) -> Tensor:
        """[S, N, F], also after the last hour."""
        angle = 2 * pi * self.hour / HOURS
        seen = [
            2 * self.charge - 1,
            torch.full_like(self.charge, sin(angle)),
            torch.full_like(self.charge, cos(angle)),
            5 * (self._price * PRICE[min(self.hour, HOURS - 1)] - 0.16),
            2 * (self._price - 1),
            2 * (self._sky - 0.7),
        ]
        return torch.stack(seen, -1)

    def step(self, action: Tensor) -> Tensor:
        """One hour with an action [S, N] between -1, to discharge, and 1. Returns minus what it costs."""
        power = action.clamp(-1, 1) * POWER_KW
        into = power.clamp(min=0).minimum((1 - self.charge) * CAPACITY_KWH / EFFICIENCY)
        out = (-power).clamp(min=0).minimum(self.charge * CAPACITY_KWH * EFFICIENCY)
        bought = (DEMAND_KW[self.hour] - self._sky * SUN_KW[self.hour] + into - out).clamp(min=0)
        paid = self._price * PRICE[self.hour] * bought + WEAR * (into + out)
        self.charge = (self.charge + (into * EFFICIENCY - out / EFFICIENCY) / CAPACITY_KWH).clamp(0, 1)
        self.hour += 1
        return -paid


def best_plan(charge: float, price: float, sky: float) -> tuple[np.ndarray, float]:
    """The actions [24] that pay the least that day, and what they pay.

    It is a linear program with what is charged, discharged and bought every hour.
    """
    so_far, each, zero = np.tril(np.ones((HOURS, HOURS))), np.eye(HOURS), np.zeros((HOURS, HOURS))
    stored = [EFFICIENCY * so_far, -so_far / EFFICIENCY, zero]
    limits = np.block([stored, [-part for part in stored], [each, -each, -each]])
    room = [
        np.full(HOURS, CAPACITY_KWH * (1 - charge)),
        np.full(HOURS, CAPACITY_KWH * charge),
        sky * np.array(SUN_KW) - np.array(DEMAND_KW),
    ]
    costs = np.concatenate([np.full(2 * HOURS, WEAR), price * np.array(PRICE)])
    bounds = [(0, POWER_KW)] * (2 * HOURS) + [(0, None)] * HOURS
    found = linprog(costs, A_ub=limits, b_ub=np.concatenate(room), bounds=bounds, method="highs")
    if found.x is None or found.fun is None:
        raise RuntimeError(f"there is no best plan: {found.message}")
    into, out, _ = found.x.reshape(3, HOURS)
    return (into - out) / POWER_KW, float(found.fun)


def rule(obs: Tensor) -> Tensor:
    """It charges around noon and discharges in the evening, without looking at anything but the clock."""
    hour = (torch.atan2(obs[..., 1], obs[..., 2]) * HOURS / (2 * pi)).round() % HOURS
    return 0.5 * ((hour >= 8) & (hour <= 15)).float() - 0.5 * ((hour >= 17) & (hour <= 22)).float()


@cache
def exam() -> Tensor:
    """The days in which everybody is judged, [3, 64]: charge at the start, prices and sky."""
    drawn = torch.rand(3, 64, generator=Generator().manual_seed(12345))
    return torch.stack([drawn[0], 0.6 + 0.8 * drawn[1], 0.2 + drawn[2]])


def paid(act: Policy, members: int = 1, where: torch.device = CPU) -> Tensor:
    """What each network pays on average in the days of the exam, [S]. ``act`` goes from [S, N, F] to [S, N]."""
    days = Days(*exam().to(where)[:, None].expand(-1, members, -1))
    return -torch.stack([days.step(act(days.obs())) for _ in range(HOURS)]).sum(0).mean(-1)


@cache
def limits() -> tuple[float, float]:
    """What an idle battery and the best plans pay in the exam."""
    best = [best_plan(*(number.item() for number in day))[1] for day in exam().unbind(1)]
    return paid(lambda obs: 0 * obs[..., 0]).item(), float(np.mean(best))


def score(act: Policy, members: int = 1, where: torch.device = CPU) -> list[float]:
    """0 is an idle battery and 1 the best plan."""
    idle, best = limits()
    return [(idle - each.item()) / (idle - best) for each in paid(act, members, where)]
