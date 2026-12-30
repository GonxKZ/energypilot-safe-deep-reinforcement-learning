"""The three ways of turning what a network says into actions, each with its exact density.

``active`` is 0 where an action has no effect, such as the charger of an absent car. Those numbers add nothing to a density
or to an entropy, so nothing is learned from them.
"""

from math import log, pi, sqrt

import torch
from torch import Generator, Tensor, nn
from torch.nn.functional import softplus

from energypilot.contracts.learning import Policy

LEAST_DEVIATION = 0.05  # of a truncated normal, whose box goes from -1 to 1
LOG_DEVIATIONS = (-5.0, 2.0)  # of a squashed normal, before the tangent
LAST = 1 - 2**-24  # the number of single precision that goes before 1


def _normal(distance: Tensor, log_deviation: Tensor) -> Tensor:
    """Log-density of a normal at so many deviations from its centre."""
    return -0.5 * distance.square() - log_deviation - 0.5 * log(2 * pi)


def _log_slope(before: Tensor) -> Tensor:
    """Logarithm of the derivative of the tangent, 1 - tanh^2. This way of writing it is exact where the tangent is already 1."""
    return 2 * (log(2) - before - softplus(-2 * before))


class SquashedNormal(nn.Module):
    """A normal that goes through a hyperbolic tangent. ``net`` gives the centre and the log-deviation of every action."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def mean(self, obs: Tensor) -> Tensor:
        return torch.tanh(self._before(obs)[0])

    def act(self, obs: Tensor, active: Tensor, noise: Tensor) -> tuple[Tensor, Tensor]:
        """The action [S, B, A] that comes from a draw of the standard normal, and its density [S, B].

        The gradient goes through both, and that is how SAC learns.
        """
        centre, log_deviation = self._before(obs)
        before = centre + log_deviation.exp() * noise
        density = _normal(noise, log_deviation) - _log_slope(before)
        return torch.tanh(before), (density * active).sum(-1)

    def sample(self, obs: Tensor, active: Tensor, generator: Generator | None = None) -> tuple[Tensor, Tensor]:
        return self.act(obs, active, torch.randn(active.shape, dtype=obs.dtype, device=obs.device, generator=generator))

    def log_prob(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        """An action that was rounded to 1 is read as the last number before it."""
        centre, log_deviation = self._before(obs)
        before = torch.atanh(action.clamp(-LAST, LAST))
        density = _normal((before - centre) * torch.exp(-log_deviation), log_deviation) - _log_slope(before)
        return (density * active).sum(-1)

    def _before(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Centre and log-deviation before the tangent."""
        centre, log_deviation = self.net(obs).chunk(2, -1)
        return centre, log_deviation.clamp(*LOG_DEVIATIONS)


class TruncatedNormal(nn.Module):
    """A normal cut to the box, with the centre inside and one deviation per action that does not depend on the home.

    The actions of an expert are often at an end of the box, and there a squashed normal has no density.
    """

    def __init__(self, net: nn.Module, actions: int, deviation: Tensor) -> None:
        """``deviation`` [S] is where the one of each network starts, the same for its ``actions``."""
        super().__init__()
        if not (deviation > LEAST_DEVIATION).all():
            raise ValueError(
                f"a truncated normal cannot start with a deviation of {deviation.min():g}, only above {LEAST_DEVIATION}"
            )
        self.net = net
        self.spare = nn.Parameter((deviation - LEAST_DEVIATION).log().view(-1, 1, 1).repeat(1, 1, actions))

    @property
    def deviation(self) -> Tensor:
        """[S, 1, A]. It is added to the minimum, and not cut there, because a cut would leave it without gradient."""
        return LEAST_DEVIATION + self.spare.exp()

    def mean(self, obs: Tensor) -> Tensor:
        """The most likely action, which is where the normal has its centre."""
        return torch.tanh(self.net(obs))

    def sample(self, obs: Tensor, active: Tensor, generator: Generator | None = None) -> tuple[Tensor, Tensor]:
        centre, deviation = self.mean(obs), self.deviation
        below, above = self._sides(centre, deviation)
        level = torch.rand(active.shape, dtype=obs.dtype, device=obs.device, generator=generator)
        action = centre + sqrt(2) * deviation * torch.erfinv(level * (below + above) - below)
        action = action.clamp(-1.0, 1.0)  # with rounding, the inverse may come out a little beyond
        return action, self._density(centre, deviation, action, active)

    def log_prob(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        return self._density(self.mean(obs), self.deviation, action, active)

    @staticmethod
    def _sides(centre: Tensor, deviation: Tensor) -> tuple[Tensor, Tensor]:
        """Twice the mass of the normal between each end of the box and the centre. Added, they lose no digit."""
        below, above = (torch.erf((1 + side * centre) / (sqrt(2) * deviation)) for side in (1, -1))
        return below, above

    def _density(self, centre: Tensor, deviation: Tensor, action: Tensor, active: Tensor) -> Tensor:
        below, above = self._sides(centre, deviation)
        density = _normal((action - centre) / deviation, deviation.log()) - torch.log(0.5 * (below + above))
        return (density * active).sum(-1)


class FreeNormal(nn.Module):
    """A normal without limits, with one deviation per action. Whoever carries out the action cuts it to the box.

    PPO keeps the proposal as it was drawn: the density of an action that has been cut would be another one.
    """

    def __init__(self, net: nn.Module, actions: int, deviation: Tensor) -> None:
        """``deviation`` [S] is where the one of each network starts, the same for its ``actions``."""
        super().__init__()
        self.net = net
        self.log_deviation = nn.Parameter(deviation.log().view(-1, 1, 1).repeat(1, 1, actions))

    def mean(self, obs: Tensor) -> Tensor:
        return self.net(obs)

    def sample(self, obs: Tensor, active: Tensor, generator: Generator | None = None) -> tuple[Tensor, Tensor]:
        noise = torch.randn(active.shape, dtype=obs.dtype, device=obs.device, generator=generator)
        action = self.mean(obs) + self.log_deviation.exp() * noise
        return action, (_normal(noise, self.log_deviation) * active).sum(-1)

    def log_prob(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
        distance = (action - self.mean(obs)) * torch.exp(-self.log_deviation)
        return (_normal(distance, self.log_deviation) * active).sum(-1)

    def entropy(self, active: Tensor) -> Tensor:
        """[S, B]"""
        return ((self.log_deviation + 0.5 * (1 + log(2 * pi))) * active).sum(-1)


_heads: tuple[type[Policy], ...] = (SquashedNormal, TruncatedNormal, FreeNormal)
