"""The scale of what a network sees. It is measured once, with the scenarios of training, and it travels with the weights."""

from typing import Self

from torch import Tensor, nn


class FrozenNormalizer(nn.Module):
    """Take away the mean and divide by the deviation.

    Both stay as they were measured. If they moved while a policy learns, or while it is evaluated, the same home would be
    seen in a different way from one day to the next.
    """

    mean: Tensor
    deviation: Tensor

    def __init__(self, mean: Tensor, deviation: Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("deviation", deviation)

    @classmethod
    def measured(cls, examples: Tensor, least: float = 0.05) -> Self:
        """From examples [..., F]. No deviation goes below ``least``.

        Without that minimum, what hardly moved in training would be enormous as soon as it moved a little more.
        """
        flat = examples.flatten(0, -2)
        broken = (~flat.isfinite()).any(0).nonzero()
        if broken.numel():
            raise ValueError(f"feature {broken[0].item()} has examples that are not finite")
        return cls(flat.mean(0), flat.std(0).clamp(min=least))

    def forward(self, obs: Tensor) -> Tensor:
        return (obs - self.mean) / self.deviation
