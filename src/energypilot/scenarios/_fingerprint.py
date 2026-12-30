"""One number that says whether two banks are the same."""

import hashlib
from collections.abc import Iterator
from dataclasses import fields, is_dataclass, replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from energypilot.contracts.scenario import ScenarioBank


def fingerprinted(bank: ScenarioBank, recipe: str) -> ScenarioBank:
    """The bank with the SHA-256 of its recipe and of everything it holds."""
    digest = hashlib.sha256(recipe.encode())
    for part in _parts(replace(bank, fingerprint="")):
        digest.update(part)
    return replace(bank, fingerprint=digest.hexdigest())


def _parts(value: object) -> Iterator[bytes]:
    if is_dataclass(value):
        for field in fields(value):
            yield field.name.encode()
            yield from _parts(getattr(value, field.name))
    elif isinstance(value, np.ndarray):
        array = cast("NDArray[Any]", value)
        yield repr(array.shape).encode()
        # The last digits of a logarithm depend on the processor. Adding zero makes -0.0 the same as 0.0.
        yield (np.round(array.astype(np.float64), 6) + 0.0).tobytes()
    else:
        yield repr(value).encode()
