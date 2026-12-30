"""Rainflow counting: which cycles a battery did, when small ones happen inside big ones.

The rules are those of ASTM E1049-85 (2017), section 5.4.4. The life that each cycle takes is that of Xu and others,
arXiv 1707.04567, equation 24, for lithium batteries of nickel, manganese and cobalt.
"""

from typing import NamedTuple

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.jit import jit


class Cycles(NamedTuple):
    """Range of every cycle. A half cycle is a way up or a way down that nothing closed."""

    full: Floats
    rises: Floats
    falls: Floats


@jit
def rainflow(history: Floats) -> Cycles:
    full, rises, falls = np.empty(history.size), np.empty(history.size), np.empty(history.size)
    fulls = up = down = 0
    turns = np.empty(history.size)  # peaks and valleys that are still open
    height = 0
    for t in range(history.size):
        value = history[t]
        if height and value == turns[height - 1]:
            continue
        if height > 1 and (turns[height - 1] > turns[height - 2]) == (value > turns[height - 1]):
            height -= 1  # it goes on in the same direction, so the last one was not a turn
        turns[height] = value
        height += 1
        # The last range closes the one before it when it is not smaller. As the point is moved while the battery goes
        # on in the same direction, a range that is closed here would also be closed at the turn.
        while height > 2 and abs(turns[height - 1] - turns[height - 2]) >= abs(turns[height - 2] - turns[height - 3]):
            before = turns[height - 2] - turns[height - 3]
            if height > 3:
                full[fulls] = abs(before)
                fulls += 1
                turns[height - 3] = turns[height - 1]
                height -= 2
                continue
            if before > 0:  # it holds the first point of the history, so it is only a half
                rises[up] = before
                up += 1
            else:
                falls[down] = -before
                down += 1
            turns[0], turns[1] = turns[1], turns[2]
            height -= 1
    for i in range(1, height):
        step = turns[i] - turns[i - 1]
        if step > 0:
            rises[up] = step
            up += 1
        else:
            falls[down] = -step
            down += 1
    return Cycles(full[:fulls], rises[:up], falls[:down])


@jit
def spent_life(charge: Floats) -> Floats:
    """Part of its life that each battery spends, [M], from its state of charge between 0 and 1, [T, M].

    A way down spends as much as the whole cycle and a way up spends nothing, as the authors do (section III). So a
    battery that ends lower than it began pays for that way down, and the next scenario begins with a clean sheet.
    """
    life = np.zeros(charge.shape[1])
    for battery in range(charge.shape[1]):
        cycles = rainflow(charge[:, battery].copy())
        life[battery] = 5.24e-4 * ((cycles.full**2.03).sum() + (cycles.falls**2.03).sum())
    return life
