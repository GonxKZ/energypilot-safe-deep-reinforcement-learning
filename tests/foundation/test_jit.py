"""The physics compiles on any machine, also where no folder can be written."""

import errno
import tempfile

import pytest

from energypilot.jit import jit


def double(x: float) -> float:
    return 2 * x


def test_the_compiled_function_says_the_same() -> None:
    assert jit(double)(1.5) == 3.0


def test_where_nothing_can_be_written_the_result_is_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(**_: object) -> None:
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(tempfile, "TemporaryFile", refuse)  # with this, numba finds out whether a folder can be written

    assert jit(double)(1.5) == 3.0
