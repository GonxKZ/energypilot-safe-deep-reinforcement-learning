"""One optimizer for many networks, each with its own learning rate."""

from collections.abc import Iterable
from math import pi

import torch
from torch import Tensor, nn

from energypilot.networks.ensemble import descend


class EnsembleAdam:
    """Adam with a rate for each network and, if they are asked for, a limit for its gradient and a decay.

    The Adam of PyTorch takes a single rate. Its step is proportional to it, so here everybody takes the step of the fastest
    network and then each one goes back to its own part of the way. The fastest does exactly what it would do alone.

    Every parameter has the network in its first axis, and the others may be two.
    """

    def __init__(
        self,
        named: Iterable[tuple[str, nn.Parameter]],
        rates: Tensor,
        *,
        eps: float = 1e-8,
        limit: Tensor | None = None,
        decay: int | None = None,
    ) -> None:
        """``rates`` and ``limit`` have one number per network. With ``decay``, the rates follow half a cosine and are zero
        after that many steps."""
        self._named = dict(named)
        fastest = float(rates.max())
        on_cuda = rates.device.type == "cuda"
        # On a graphics card, a single operation for all the tensors, which can be captured in a graph. On a processor that one
        # rounds the end of each tensor in another way, and a network would not learn the same alone and in company.
        self._adam = torch.optim.Adam(self._named.values(), lr=fastest, eps=eps, fused=on_cuda or None, capturable=on_cuda)
        for parameter in self._named.values():  # what Adam makes in its first step, so that a state can be loaded before it
            self._adam.state[parameter] = {
                "step": torch.zeros((), device=rates.device),
                "exp_avg": torch.zeros_like(parameter),
                "exp_avg_sq": torch.zeros_like(parameter),
            }
        self._limit, self._decay = limit, decay
        self._part = (rates / fastest).view(-1, 1, 1)
        self._together = decay is None and bool((rates == fastest).all())

    def descend(self, loss: Tensor) -> None:
        """One step down the gradient of ``loss``, which has to be added over the networks."""
        if self._together:
            descend(loss, self._adam, limit=self._limit)
            return
        before = [parameter.detach().clone() for parameter in self._named.values()]
        descend(loss, self._adam, limit=self._limit)
        part = self._part * self._decayed()
        with torch.no_grad():
            for parameter, start in zip(self._named.values(), before, strict=True):
                parameter.copy_(start.lerp_(parameter, part))

    def moments(self) -> dict[str, Tensor]:
        """The memory of Adam, by the name of each parameter. They are the tensors themselves and not copies."""
        return {
            f"{name}.{moment}": value
            for name, parameter in self._named.items()
            for moment, value in self._adam.state[parameter].items()
        }

    def _decayed(self) -> Tensor | float:
        """Which part of the rate is left. It is read from the tensor that counts the steps, so a graph can also do it."""
        if self._decay is None:
            return 1.0
        taken = self._adam.state[next(iter(self._named.values()))]["step"] - 1
        return 0.5 * (1 + torch.cos(pi * (taken / self._decay).clamp(max=1.0)))
