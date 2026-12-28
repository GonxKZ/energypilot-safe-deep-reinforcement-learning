"""Typed door to numba, which ships no type information."""

from collections.abc import Callable
from typing import Any, cast

import numba  # pyright: ignore[reportMissingTypeStubs]


def jit[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Compile for one thread. Same signature, numpy errors and the result cached on disk."""
    compiled: Any = numba.njit(cache=True, nogil=True, error_model="numpy")(function)  # pyright: ignore[reportUnknownMemberType]
    return cast("Callable[P, R]", compiled)
