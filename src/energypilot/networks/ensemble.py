"""S independent networks in one tensor, with the network axis first.

The loss is averaged inside each network and added over them, so the gradient of one never depends on another.
"""

from collections.abc import Iterable, Sequence
from functools import reduce
from itertools import pairwise
from math import sqrt
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


class EnsembleLinear(nn.Module):
    """One linear layer per network. Network s draws its weights from ``generators[s]``, however many there are.

    On a CPU, a network gives the same numbers alone and in company, except for a layer with a single output: there MKL
    has another routine for a single network, and the last digit may change.
    """

    def __init__(self, inputs: int, outputs: int, generators: Sequence[torch.Generator]) -> None:
        super().__init__()
        bound = 1 / sqrt(inputs)  # the same start as nn.Linear
        drawn = [torch.rand(inputs, outputs, generator=generator) for generator in generators]
        self.weight = nn.Parameter(bound * (2 * torch.stack(drawn) - 1))  # [S, inputs, outputs]
        self.bias = nn.Parameter(torch.zeros(len(generators), 1, outputs))

    def forward(self, x: Tensor) -> Tensor:
        """From [S, B, inputs] to [S, B, outputs]."""
        return torch.baddbmm(self.bias, x, self.weight)


def ensemble_mlp(sizes: Sequence[int], generators: Sequence[torch.Generator]) -> nn.Sequential:
    """Layers of the given ``sizes`` with ReLU between them and nothing after the last."""
    layers: list[nn.Module] = []
    for inputs, outputs in pairwise(sizes):
        layers += [EnsembleLinear(inputs, outputs, generators), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def clip_per_network(parameters: Iterable[nn.Parameter], limit: float) -> None:
    """Shorten the gradient of every network whose norm is above ``limit``. The usual function would mix them."""
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    # Added one by one: PyTorch adds a stack in another order when there is only one network, and the last digit changes.
    norm = reduce(torch.add, [gradient.flatten(1).square().sum(1) for gradient in gradients]).sqrt()  # [S]
    factor = (limit / (norm + 1e-6)).clamp(max=1.0)
    for gradient in gradients:
        gradient.mul_(factor.view(-1, *[1] * (gradient.dim() - 1)))


def parameters_of(optimizer: Optimizer) -> list[nn.Parameter]:
    groups: list[dict[str, Any]] = optimizer.param_groups  # pyright: ignore[reportUnknownMemberType]
    return [parameter for group in groups for parameter in group["params"]]


def descend(loss: Tensor, optimizer: Optimizer, *, limit: float | None = None) -> None:
    """One step of every network. With a ``limit``, the norm of each gradient is clipped on its own."""
    optimizer.zero_grad(set_to_none=True)
    loss.backward()  # pyright: ignore[reportUnknownMemberType]
    if limit is not None:
        clip_per_network(parameters_of(optimizer), limit)
    optimizer.step()  # pyright: ignore[reportUnknownMemberType]
