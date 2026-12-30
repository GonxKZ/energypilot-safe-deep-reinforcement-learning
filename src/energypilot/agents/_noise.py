"""Random numbers of a learner. Whoever has the same seeds and the same company learns the same."""

from collections.abc import Sequence

import numpy as np
import torch
from torch import Generator, Tensor

WEIGHTS, NOISE = 0, 1  # what the numbers of a seed are for, so that neither depends on how many the other took


def weight_generators(seeds: Sequence[int]) -> list[Generator]:
    """One for each network, always on the processor: the same seed starts from the same weights on any machine."""
    return [Generator().manual_seed(_derived([seed, WEIGHTS])) for seed in seeds]


class Noise:
    """Numbers [S, ...] for the networks of those ``seeds``.

    On a processor every network has its own generator, so it learns the same alone and in company. On a graphics card there is
    one for all of them, which draws everything at once: there, a run is repeated only with the same company.
    """

    def __init__(self, seeds: Sequence[int], where: torch.device) -> None:
        self._where = where
        self._share = len(seeds) if where.type == "cuda" else 1  # networks that take their numbers from each generator
        groups = [seeds] if where.type == "cuda" else [[seed] for seed in seeds]
        self.generators = [Generator(where).manual_seed(_derived([*group, NOISE])) for group in groups]

    def normal(self, *shape: int) -> Tensor:
        drawn = [torch.randn(self._share, *shape, device=self._where, generator=each) for each in self.generators]
        return torch.cat(drawn)

    def uniform(self, *shape: int) -> Tensor:
        """Between 0 and 1."""
        drawn = [torch.rand(self._share, *shape, device=self._where, generator=each) for each in self.generators]
        return torch.cat(drawn)

    def order(self, count: int) -> Tensor:
        """The numbers from 0 to ``count`` shuffled for each network, [S, count]. ``randperm`` cannot be captured in a graph."""
        return self.uniform(count).argsort(1)

    def state(self) -> Tensor:
        return torch.stack([generator.get_state() for generator in self.generators])

    def load(self, state: Tensor) -> None:
        for generator, saved in zip(self.generators, state.cpu(), strict=True):
            generator.set_state(saved.clone())  # PyTorch 2.16 ends the process if it is given a row of a larger tensor


def _derived(numbers: Sequence[int]) -> int:
    """A seed of 32 bits, because that is all that PyTorch reads of it on a processor."""
    return int(np.random.SeedSequence(numbers).generate_state(1)[0])
