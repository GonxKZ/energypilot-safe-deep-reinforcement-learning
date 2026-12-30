"""A learning step sent to the graphics card as a whole, instead of one operation at a time.

With small networks, a processor takes longer to send the operations than the card to do them. A CUDA graph records them once
and repeats them with a single call. https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs
"""

from collections.abc import Callable

import torch

LOOSE = 2  # steps before the capture. The first ones reserve memory and prepare libraries, and that cannot be recorded


class Captured[T]:
    """The function ``step``, which is recorded in its third call and repeated from then on. On a processor it is never recorded.

    What is recorded is what the card does, so ``step`` has to be the same every time:

    - it reads its input from tensors that already exist. Whoever has new data copies it into them;
    - it changes in place whatever it wants to keep, and the shapes are fixed;
    - it reads nothing back to Python and decides nothing with the data;
    - it draws its noise from eight generators at most. Each of them goes on from where it was, as in a loose step.

    What it returns are always the same tensors, so each call writes over the result of the one before.
    """

    def __init__(self, step: Callable[[], T], where: torch.device) -> None:
        self._step = step
        self._loose = LOOSE if where.type == "cuda" else None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._result: T | None = None

    def __call__(self) -> T:
        if self._loose is None:
            return self._step()
        if self._loose > 0:
            self._loose -= 1
            return self._step()
        if self._graph is None:
            self._graph, self._result = self._record()
        self._graph.replay()
        return self._result  # pyright: ignore[reportReturnType]

    def _record(self) -> tuple[torch.cuda.CUDAGraph, T]:
        """While it records, the card does nothing and the generators do not advance. The first replay is this same step."""
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = self._step()
        return graph, result
