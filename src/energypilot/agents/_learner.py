"""What every algorithm has besides its losses: the prices of the budgets, its noise and a state that can be saved."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor, device, nn

    from energypilot.agents._settings import PerNetwork
    from energypilot.contracts.learning import LearnerShape
    from energypilot.networks.optimizer import EnsembleAdam
    from energypilot.registry import Settings


class BaseLearner:
    """Whoever inherits from it draws its weights from ``_weights`` and hands its networks over to ``_teach`` or ``_keep``.

    What goes through those two is saved with the state, in the order in which it arrives.
    """

    def __init__(self, shape: LearnerShape, seeds: Sequence[int], where: device) -> None:
        import torch

        from energypilot.agents._noise import Noise, weight_generators

        if len(seeds) != shape.members:
            raise ValueError(f"there are {len(seeds)} seeds for {shape.members} networks")
        self.shape = shape
        self._where = where
        self._weights = weight_generators(seeds)
        self._noise = Noise(seeds, where)
        self._prices = torch.zeros(shape.members, shape.budgets, device=where)
        self._modules: dict[str, nn.Module] = {}
        self._optimizers: list[EnsembleAdam] = []

    def set_multipliers(self, multipliers: Tensor) -> None:
        self._prices.copy_(multipliers)

    def state(self) -> dict[str, Tensor]:
        return {name: value.clone() for name, value in self._tensors().items()} | {"noise": self._noise.state()}

    def load_state(self, state: Mapping[str, Tensor]) -> None:
        """All of it or nothing. The tensors stay where they were, so a captured step goes on being valid."""
        own = self._tensors()
        shapes = {name: value.shape for name, value in own.items()} | {"noise": self._noise.state().shape}
        for name, shape in shapes.items():
            if name not in state:
                raise ValueError(f"the state has no {name}")
            if state[name].shape != shape:
                raise ValueError(f"{name} has the shape {tuple(state[name].shape)} and here it is {tuple(shape)}")
        for name in state:
            if name not in shapes:
                raise ValueError(f"the state has something else: {name}")
        for name, value in own.items():
            value.copy_(state[name])
        self._noise.load(state["noise"])

    def _tensors(self) -> dict[str, Tensor]:
        """Everything that changes while it learns, by name. They are the tensors themselves and not copies."""
        named = {f"{part}.{name}": value for part, module in self._modules.items() for name, value in module.state_dict().items()}
        for optimizer in self._optimizers:
            named |= {f"adam.{name}": value for name, value in optimizer.moments().items()}
        return named | {"multipliers": self._prices}

    def _keep(self, name: str, module: nn.Module) -> None:
        self._modules[name] = module.to(self._where)

    def _teach(
        self,
        modules: Mapping[str, nn.Module],
        rates: Tensor,
        *,
        eps: float = 1e-8,
        limit: Tensor | None = None,
        decay: int | None = None,
    ) -> EnsembleAdam:
        """An optimizer for those modules together. ``rates`` has as many numbers as their weights have in the first axis."""
        from energypilot.networks.optimizer import EnsembleAdam

        for name, module in modules.items():
            self._keep(name, module)
        named = [(f"{part}.{name}", value) for part, module in modules.items() for name, value in module.named_parameters()]
        self._optimizers.append(EnsembleAdam(named, rates, eps=eps, limit=limit, decay=decay))
        return self._optimizers[-1]

    def _each(self, settings: Settings, *names: str) -> list[Tensor]:
        """Those settings with one number for each network, [S]."""
        import torch

        spread: list[Tensor] = []
        for name in names:
            value: PerNetwork = getattr(settings, name)
            numbers = value if isinstance(value, tuple) else (value,) * self.shape.members
            if len(numbers) != self.shape.members:
                raise ValueError(f"{name} has {len(numbers)} numbers and there are {self.shape.members} networks")
            spread.append(torch.tensor(numbers, dtype=torch.float32, device=self._where))
        return spread
