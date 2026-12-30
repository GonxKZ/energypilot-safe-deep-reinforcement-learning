"""A battery at home, small enough to compute what any policy is worth. It is where the estimators are examined.

Every window starts at midnight with a random charge. An hour has a price, a demand less the sun and a battery that can be asked
for five powers. The record comes from a rule that sometimes tries any of them.

The policies only look at ``FEW`` numbers. The rest are the prices of the next day and a forecast of its demand, as in the
observation of the project: what a fit has to learn to leave aside.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import pi

import numpy as np
import torch
from torch import Generator, Tensor

from energypilot.contracts.learning import Policy, Trajectories

type Floats = np.ndarray[tuple[int, ...], np.dtype[np.float64]]

POWERS_KW = (-4.0, -2.0, 0.0, 2.0, 4.0)
CAPACITY_KWH, EFFICIENCY = 8.0, 0.95
SELL, WEAR = 0.04, 0.012  # per kWh
CONTRACT_KW = 3.0  # what is bought above it is the use of the only budget
AHEAD = 24  # rows of the forecast
FEW = 8  # numbers of the observation before the forecast


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Series:
    """What the battery does not change, [n, T + 1]. The last row is the state after the window."""

    hour: Tensor
    price: Tensor
    net_kw: Tensor  # demand less sun
    sun: Tensor  # how clear the day is, from 0 to 1
    outlook: Tensor  # [n, T + 1, 2 x AHEAD] prices already published, and then the net demand that somebody forecasts


def draw_series(random: np.random.Generator, windows: int, rows: int) -> Series:
    """Prices of three periods, two peaks of demand and a sun that changes every day, with noise that lasts some hours."""
    time = np.arange(rows + 1 + AHEAD)
    hour = time % 24
    price = 0.10 + 0.05 * (hour >= 8) + 0.14 * ((hour >= 18) & (hour < 22))
    demand = 0.6 + 0.5 * np.exp(-0.5 * ((hour - 8) / 1.5) ** 2) + 1.6 * np.exp(-0.5 * ((hour - 20) / 2.0) ** 2)
    panels = 3.5 * np.maximum(np.sin((hour - 6) / 12 * pi), 0)
    sun = random.beta(2, 1.2, (windows, len(time) // 24 + 1))[:, time // 24]

    def lasting(start: float, keeps: float, noise: float) -> Floats:
        level = np.empty((windows, len(time)))
        level[:, 0] = random.normal(0, start, windows)
        for t in range(len(time) - 1):
            level[:, t + 1] = keeps * level[:, t] + random.normal(0, noise, windows)
        return level

    def following(series: Floats) -> Floats:
        """The rows that come after each one, [n, T + 1, AHEAD]."""
        return np.lib.stride_tricks.sliding_window_view(series[:, 1:], AHEAD, axis=1)

    net_kw = demand + lasting(0.35, 0.7, 0.25) - sun * panels
    prices = np.maximum(price + lasting(0.03, 0.8, 0.018), 0.02)
    # A forecast fails more the further it looks: 0.4 kW a day later, most of it in the same direction the whole day.
    wrong = random.normal(0, 0.35, (windows, rows + 1, 1)) + random.normal(0, 0.15, (windows, rows + 1, AHEAD))
    forecast = following(net_kw) + wrong * np.sqrt(np.arange(1, AHEAD + 1) / AHEAD)
    here = slice(rows + 1)
    return Series(
        hour=torch.from_numpy(np.broadcast_to(hour, sun.shape)[:, here].copy()),
        net_kw=torch.from_numpy(net_kw[:, here]),
        price=torch.from_numpy(prices[:, here]),
        sun=torch.from_numpy(sun[:, here]),
        outlook=torch.from_numpy(np.concatenate([following(prices), forecast], 2, dtype=np.float32)),
    )


def draw_start(random: np.random.Generator, windows: int) -> Tensor:
    return torch.from_numpy(random.random(windows))


def move(
    charge: Tensor, asked_kw: Tensor, *, capacity_kwh: float = CAPACITY_KWH, efficiency: float = EFFICIENCY
) -> tuple[Tensor, Tensor]:
    """Power at the meter and charge, from 0 to 1, after an hour of asking for a power."""
    taken = torch.minimum(asked_kw.clamp(min=0), (1 - charge) * capacity_kwh / efficiency)
    given = torch.minimum((-asked_kw).clamp(min=0), charge * capacity_kwh * efficiency)
    return taken - given, charge + (taken * efficiency - given / efficiency) / capacity_kwh


def look(series: Series, t: int, charge: Tensor) -> Tensor:
    """What is seen at the start of a row, [n, FEW + 2 x AHEAD]."""
    angle = 2 * pi * series.hour[:, t] / 24
    clock = [angle.sin(), angle.cos(), (2 * angle).sin(), (2 * angle).cos()]
    now = torch.stack([charge, series.price[:, t], series.net_kw[:, t], series.sun[:, t], *clock], 1)
    return torch.cat([now.float(), series.outlook[:, t]], 1)


def hour_of(obs: Tensor) -> Tensor:
    return (torch.atan2(obs[..., 4], obs[..., 5]) / (2 * pi) * 24).round().long() % 24


def _by_price(low: float, high: float) -> Callable[[Tensor], Tensor]:
    return lambda obs: torch.where(obs[..., 1] > high, 1, torch.where(obs[..., 1] < low, 3, 2))


def _rule(obs: Tensor) -> Tensor:
    hour, net = hour_of(obs), obs[..., 2]
    stores = torch.where(net < -2.5, 4, torch.where(net < -1.0, 3, 2))
    return torch.where((hour >= 18) & (hour < 23) & (net > 0.8), 1, stores)


def _cheap_hours(obs: Tensor) -> Tensor:
    hour = hour_of(obs)
    return torch.where((hour >= 18) & (hour < 22), 1, torch.where(hour < 4, 3, 2))


def _follow(obs: Tensor) -> Tensor:
    return (-obs[..., 2:3] - torch.tensor(POWERS_KW, device=obs.device)).abs().argmin(-1)


def _backwards(obs: Tensor) -> Tensor:
    hour = hour_of(obs)
    return torch.where((hour >= 17) & (hour < 21), 4, torch.where(hour < 6, 1, 2))


# Position in ``POWERS_KW`` of what each one asks for. ``random`` has none.
RULES: Mapping[str, Callable[[Tensor], Tensor]] = {
    "rule": _rule,  # stores the sun that is left over and gives it back in the evening
    "cheap-hours": _cheap_hours,  # charges until 4 and gives in the dear hours
    "threshold": _by_price(0.12, 0.24),
    "low-threshold": _by_price(0.10, 0.17),
    "follow": _follow,  # makes up for the demand of the hour
    "idle": lambda obs: torch.full(obs.shape[:-1], 2, device=obs.device),
    "backwards": _backwards,  # charges in the dear hours
}
POLICIES = (*RULES, "random")


class Habit:
    """One of the rules that, with probability ``tries``, does any of the five things. It serves as control and as candidate."""

    def __init__(self, name: str, tries: float = 0.0) -> None:
        self._rule, self._tries = RULES.get(name), tries

    def _probability(self, obs: Tensor) -> Tensor:
        """Of every power, [S, B, 5]."""
        shape = (*obs.shape[:-1], len(POWERS_KW))
        if self._rule is None:
            return obs.new_full(shape, 1 / len(POWERS_KW))
        spread = obs.new_full(shape, self._tries / len(POWERS_KW))
        return spread.scatter_add(-1, self._rule(obs)[..., None], obs.new_full((*obs.shape[:-1], 1), 1 - self._tries))

    def mean(self, obs: Tensor) -> Tensor:
        return (self._probability(obs) @ torch.arange(5.0, device=obs.device) / 2 - 1)[..., None]

    def sample(self, obs: Tensor, active: Tensor, generator: Generator | None = None) -> tuple[Tensor, Tensor]:
        probability = self._probability(obs)
        chosen = probability.flatten(0, -2).multinomial(1, generator=generator).view(*obs.shape[:-1], 1)
        action = chosen.float() / 2 - 1
        return action, self.log_prob(obs, action, active)

    def log_prob(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        place = 2 * (action + 1)
        known = self._probability(obs).gather(-1, place.round().long().clamp(0, 4))
        return torch.where(place == place.round(), known, 0.0).log()[..., 0] * active[..., 0]


def play(
    series: Series,
    charge: Tensor,
    policy: Policy,
    generator: Generator,
    *,
    capacity_kwh: float = CAPACITY_KWH,
    efficiency: float = EFFICIENCY,
) -> Trajectories:
    """Seven windows of a day, or one of a week, are a week of the calendar."""
    windows, rows = series.price.shape[0], series.price.shape[1] - 1
    active = torch.ones(windows, rows + 1, 1)
    obs, action, log_mu, reward, over = ([] for _ in range(5))
    for t in range(rows):
        obs.append(look(series, t, charge))
        proposed, density = policy.sample(obs[-1][None], active[None, :, t], generator)
        meter, charge = move(charge, 4 * proposed[0, :, 0].double(), capacity_kwh=capacity_kwh, efficiency=efficiency)
        bought = series.net_kw[:, t] + meter
        cost = series.price[:, t] * bought.clamp(min=0) - SELL * (-bought).clamp(min=0) + WEAR * meter.abs()
        action.append(proposed[0])
        log_mu.append(density[0])
        reward.append(-cost)
        over.append((bought - CONTRACT_KW).clamp(min=0))
    obs.append(look(series, rows, charge))
    return Trajectories(
        obs=torch.stack(obs, 1),
        action=torch.stack(action, 1),
        active=active,
        reward=torch.stack(reward, 1).float(),
        cost=torch.stack(over, 1).float()[..., None],
        log_mu=torch.stack(log_mu, 1),
        week=torch.arange(windows) * rows // (7 * 24),
    )
