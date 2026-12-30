"""Two records with the same shape, array by array."""

from dataclasses import fields, is_dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray


def arrays_of(record: Any, name: str = "") -> dict[str, NDArray[Any]]:
    """The arrays and tensors of a dataclass, and of the dataclasses inside it, by the path of their field."""
    if hasattr(record, "detach"):  # a tensor, told apart without importing PyTorch
        record = record.detach().cpu().numpy()
    if isinstance(record, np.ndarray):
        return {name: record}
    if is_dataclass(record):
        record = {field.name: getattr(record, field.name) for field in fields(record)}
    if not isinstance(record, dict):
        return {}
    parts = cast("dict[str, Any]", record)
    found = [arrays_of(part, f"{name}.{path}".removeprefix(".")) for path, part in parts.items()]
    return {path: array for arrays in found for path, array in arrays.items()}


def assert_same(one: Any, other: Any, message: str, *, where: Any = slice(None), atol: float = 1e-6) -> None:
    """Both records say the same in the entries ``where``. By default, up to a milliwatt or a milliwatt hour."""
    ones, others = arrays_of(one), arrays_of(other)
    assert ones, "there is nothing to compare"
    for path, array in ones.items():
        np.testing.assert_allclose(array[where], others[path][where], rtol=0, atol=atol, err_msg=f"{message}: {path}")
