"""S independent networks in one tensor, with the network axis first.

The loss is averaged inside each network and added over them, so the gradient of one never depends on another.
"""

from collections.abc import Callable, Iterable, Sequence
from functools import reduce
from itertools import pairwise
from math import sqrt
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


class EnsembleLinear(nn.Module):
    """One linear layer per network. Network s draws its weights from ``generators[s]``, however many there are.

    On a CPU, a network gives the same numbers alone and in company.
    """

    def __init__(self, inputs: int, outputs: int, generators: Sequence[torch.Generator], *, gain: float | None = None) -> None:
        """With a ``gain`` the weights start orthogonal and of that size, as is usual in PPO."""
        super().__init__()
        if gain is None:
            bound = 1 / sqrt(inputs)  # the same start as nn.Linear
            drawn = [bound * (2 * torch.rand(inputs, outputs, generator=generator) - 1) for generator in generators]
        else:
            drawn = [nn.init.orthogonal_(torch.empty(inputs, outputs), gain, generator) for generator in generators]
        self.weight = nn.Parameter(torch.stack(drawn))  # [S, inputs, outputs]
        self.bias = nn.Parameter(torch.zeros(len(generators), 1, outputs))

    def forward(self, x: Tensor) -> Tensor:
        """From [S, B, inputs] to [S, B, outputs]."""
        if self.weight.shape[-1] == 1:
            # The product of matrices has special routines for a single column. MKL has another one when there is only one
            # network, which changes the last digit, and on a graphics card PyTorch compiles one with Triton to go back.
            return (x * self.weight.mT).sum(-1, keepdim=True) + self.bias
        return torch.baddbmm(self.bias, x, self.weight)


class EnsembleNorm(nn.Module):
    """Layer normalization, with a scale and a shift that every network learns on its own."""

    def __init__(self, members: int, features: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(members, 1, features))
        self.shift = nn.Parameter(torch.zeros(members, 1, features))

    def forward(self, x: Tensor) -> Tensor:
        return torch.addcmul(self.shift, nn.functional.layer_norm(x, x.shape[-1:]), self.scale)


def ensemble_mlp(
    sizes: Sequence[int],
    generators: Sequence[torch.Generator],
    *,
    activation: Callable[[], nn.Module] = nn.ReLU,
    gains: Sequence[float] | None = None,
    layer_norm: bool = False,
) -> nn.Sequential:
    """Layers of the given ``sizes`` with an activation between them and nothing after the last.

    ``gains`` has one number per layer and makes them start orthogonal. ``layer_norm`` normalizes before each activation.
    """
    pairs = list(pairwise(sizes))
    layers: list[nn.Module] = []
    for (inputs, outputs), gain in zip(pairs, gains or [None] * len(pairs), strict=True):
        layers.append(EnsembleLinear(inputs, outputs, generators, gain=gain))
        layers += [EnsembleNorm(len(generators), outputs)] if layer_norm else []
        layers.append(activation())
    return nn.Sequential(*layers[: -2 if layer_norm else -1])


def clip_per_network(parameters: Iterable[nn.Parameter], limit: float | Tensor) -> None:
    """Shorten the gradient of every network whose norm is above ``limit``. The usual function would mix them.

    The limit may be a tensor [S] with one for each network.
    """
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    # Added one by one: PyTorch adds a stack in another order when there is only one network, and the last digit changes.
    norm = reduce(torch.add, [gradient.flatten(1).square().sum(1) for gradient in gradients]).sqrt()  # [S]
    factor = (limit / (norm + 1e-6)).clamp(max=1.0)
    for gradient in gradients:
        gradient.mul_(factor.view(-1, *[1] * (gradient.dim() - 1)))


def parameters_of(optimizer: Optimizer) -> list[nn.Parameter]:
    groups: list[dict[str, Any]] = optimizer.param_groups  # pyright: ignore[reportUnknownMemberType]
    return [parameter for group in groups for parameter in group["params"]]


def descend(loss: Tensor, optimizer: Optimizer, *, limit: float | Tensor | None = None) -> None:
    """One step of every network. With a ``limit``, the norm of each gradient is clipped on its own.

    Only what the ``optimizer`` moves gets a gradient. A policy learns through its critic, which is not to be touched.
    """
    learning = parameters_of(optimizer)
    optimizer.zero_grad(set_to_none=True)
    loss.backward(inputs=learning)  # pyright: ignore[reportUnknownMemberType]
    if limit is not None:
        clip_per_network(learning, limit)
    optimizer.step()  # pyright: ignore[reportUnknownMemberType]
