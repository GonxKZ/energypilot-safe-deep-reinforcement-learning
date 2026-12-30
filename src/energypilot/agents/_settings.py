"""Numbers that a file can give once for all the networks or one by one, so that a single run compares many settings."""

from collections.abc import Callable
from typing import Annotated

from pydantic import AfterValidator, PositiveInt

from energypilot.registry import Settings

type PerNetwork = float | tuple[float, ...]


def _each(fits: Callable[[float], bool], range_: str) -> AfterValidator:
    def check(value: float | tuple[float, ...]) -> float | tuple[float, ...]:
        for number in value if isinstance(value, tuple) else (value,):
            if not fits(number):
                raise ValueError(f"{number} is not {range_}")
        return value

    return AfterValidator(check)


Positive = Annotated[PerNetwork, _each(lambda number: number > 0, "above 0")]
NotNegative = Annotated[PerNetwork, _each(lambda number: number >= 0, "0 or more")]
Share = Annotated[PerNetwork, _each(lambda number: 0 <= number <= 1, "between 0 and 1")]


class CriticSettings(Settings):
    """Of the algorithms that learn from any transition: SAC, IQL and CQL."""

    hidden: tuple[PositiveInt, ...] = (256, 256)
    critics: PositiveInt = 2  # the most pessimistic of them counts
    layer_norm: bool = False  # in the critics
    actor_rate: Positive = 3e-4
    critic_rate: Positive = 3e-4
    discount: Share = 0.99
    target_rate: Share = 0.005  # how much the targets approach the critics in each step; with 1 there are no targets
    reward_scale: Positive = 1.0  # of the costs too
