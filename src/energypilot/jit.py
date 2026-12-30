"""Typed door to numba, which ships no type information."""

from collections.abc import Callable
from typing import Any, cast

import numba  # pyright: ignore[reportMissingTypeStubs]


def jit[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Compile for one thread. Same signature, numpy errors and the result cached on disk, if there is where to write it."""
    njit: Any = numba.njit  # pyright: ignore[reportUnknownMemberType]
    options = {"nogil": True, "error_model": "numpy"}
    try:
        compiled = njit(cache=True, **options)(function)
    except RuntimeError:  # numba does not even read its cache if the folder cannot be written, as in a read-only container
        compiled = njit(**options)(function)
    return cast("Callable[P, R]", compiled)
