"""The functions of state and action over which the regression is done, learned by a network."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from math import cos, pi

import torch
from torch import Generator, Tensor
from torch.nn.functional import pad
from torch.optim import Adam

from energypilot.contracts.learning import Trajectories
from energypilot.estimation._fits import Basis, recorded_pairs, units
from energypilot.estimation._reading import NetworkSettings
from energypilot.networks.ensemble import EnsembleLinear, descend, ensemble_mlp

TOGETHER = 20  # steps that a graphics card takes in one go


@torch.enable_grad()
def learn(data: Trajectories, proposals: Sequence[Tensor], settings: NetworkSettings, seeds: Sequence[int]) -> list[list[Basis]]:
    """For each policy, what its networks look at, one per seed: a constant and the last hidden layer.

    A network has one output for each quantity and number of rows left, and each learns from the one before, as told by a copy
    that follows the network slowly. All of them learn at once, but the seed decides how a network starts and which rows it
    sees, so what it learns of a policy does not depend on the others.
    """
    where, (windows, rows), fits = data.obs.device, data.reward.shape, len(seeds)
    recorded, total = recorded_pairs(data), torch.cat([data.reward[..., None], data.cost], -1).flatten(0, 1)
    middle, spread = units(recorded)
    usual, noise = total.mean(0), total.std(0).clamp(min=1e-6)
    now, next_obs = recorded.flatten(0, 1), data.obs[:, 1:].flatten(0, 1)
    draws = max(len(proposal) for proposal in proposals)
    later = torch.stack([proposal[:, :, 1:].expand(draws, -1, -1, -1) for proposal in proposals]).flatten(2, 3)
    policy = torch.arange(len(proposals), device=where).repeat_interleave(fits)[:, None]  # of every network
    left = torch.arange(1, rows + 1, device=where)[:, None]

    # Whoever plays as many rows as the record obtains about the same. The network learns the difference.
    def value(network: Callable[[Tensor], Tensor], pairs: Tensor) -> Tensor:
        """With one row left, with two and so on, [S, B, T, 1 + M]."""
        return left * usual + 3 * noise * network((pairs - middle) / spread).view(*pairs.shape[:-1], rows, -1)

    sizes = (len(middle), settings.width, settings.width, rows * len(usual))
    network = ensemble_mlp(sizes, [Generator().manual_seed(seed) for _ in proposals for seed in seeds]).to(where)
    behind = deepcopy(network).requires_grad_(False)
    rate = torch.tensor(settings.rate, device=where)
    optimizer = Adam(network.parameters(), rate, capturable=where.type == "cuda")
    random = Generator(where).manual_seed(seeds[0])

    def pick(most: int) -> Tensor:
        """Numbers below ``most``, [S, B]. Those of a seed are the same for every policy."""
        return torch.randint(most, (fits, settings.batch), generator=random, device=where).repeat(len(proposals), 1)

    def steps() -> None:
        for _ in range(TOGETHER):
            row, draw = pick(windows * rows), pick(draws)
            with torch.no_grad():
                then = value(behind, torch.cat([next_obs[row], later[policy, draw, row]], -1))
                target = total[row][:, :, None] + pad(then[:, :, :-1], (0, 0, 1, 0))  # with one row left, nothing comes after
            wrong = (value(network, now[row]) - target) / noise
            descend(wrong.square().mean((1, 2, 3)).sum(), optimizer)
            with torch.no_grad():
                for old, new in zip(behind.parameters(), network.parameters(), strict=True):
                    old.lerp_(new, settings.follows)

    run = steps
    for done in range(0, settings.steps, TOGETHER):
        rate.fill_(settings.rate * (0.51 + 0.49 * cos(pi * done / settings.steps)))
        if where.type == "cuda" and done == 2 * TOGETHER:  # the first ones reserve memory, and that cannot be recorded
            run = _recorded(steps)
        run()

    hidden = [(layer.weight, layer.bias) for layer in behind if isinstance(layer, EnsembleLinear)][:-1]
    seen = [_seen_by([(weight[one], bias[one]) for weight, bias in hidden], middle, spread) for one in range(len(policy))]
    return [seen[first : first + fits] for first in range(0, len(seen), fits)]


def _seen_by(layers: Sequence[tuple[Tensor, Tensor]], middle: Tensor, spread: Tensor) -> Basis:
    def basis(pairs: Tensor) -> Tensor:
        seen = (pairs - middle) / spread
        for weight, bias in layers:
            seen = (seen @ weight + bias).relu()
        return torch.cat([torch.ones_like(seen[..., :1]), seen], -1).double()

    return basis


def _recorded(steps: Callable[[], None]) -> Callable[[], None]:
    """The same operations, sent to the graphics card with a single call. Sending them one by one takes longer than doing them."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        steps()
    return graph.replay
