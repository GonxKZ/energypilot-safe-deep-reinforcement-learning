"""New processes that use one thread each."""

import os
from collections.abc import Callable, Generator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from multiprocessing import get_context
from typing import Any

# Every library reads its own when it is loaded, so they have to be there before the process begins.
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS")


@contextmanager
def processes(number: int, begin: Callable[..., None], *arguments: Any) -> Generator[ProcessPoolExecutor]:
    """A pool whose processes call ``begin(*arguments)`` first. They start from nothing, so they inherit no lock or thread."""
    before = {name: os.environ.get(name) for name in THREADS}
    os.environ.update(dict.fromkeys(THREADS, "1"))
    try:
        with ProcessPoolExecutor(number, mp_context=get_context("spawn"), initializer=begin, initargs=arguments) as pool:
            yield pool
    except BrokenProcessPool:
        # Linux kills whoever takes the last of the memory, without a word.
        raise ChildProcessError(
            "a process died before it finished. If the machine ran out of memory, use fewer copies or fewer processes"
        ) from None
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value
