"""The nearest power that fits in a community, compiled. ``projection`` is its door.

What fits is nested: each unit in its own limits, the units of a home in those of the home, and the homes in those of the
community. So the answer has a closed form, ``clip(asked - cut, low, high)``. The cut is the same for the whole community,
except in a home that is at its own limit, which has another one.
"""

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.jit import jit

type Range = tuple[Floats, Floats]  # the least and the most

ROUNDING_KW = 1e-9  # less than this is nothing
CLOSE_KW = 1e-11  # two sums this near are the same
MOST_STEPS = 200  # a search needs about three; this only makes sure that it ends


@jit
def _total(asked: Floats, units: Range, homes: Range, cut: float) -> tuple[float, int, int]:
    """Sum of the homes when every request loses ``cut``, and how many units would follow if the cut grew or if it shrank."""
    total, falling, rising = 0.0, 0, 0
    for b in range(asked.shape[0]):
        home, may_fall, may_rise = 0.0, 0, 0
        for i in range(asked.shape[1]):
            low, high, power = units[0][b, i], units[1][b, i], asked[b, i] - cut
            home += min(max(power, low), high)
            may_fall += low < power <= high
            may_rise += low <= power < high
        least, most = homes[0][b], homes[1][b]
        total += min(max(home, least), most)
        if least < home <= most:
            falling += may_fall
        if least <= home < most:
            rising += may_rise
    return total, falling, rising


@jit
def _search(asked: Floats, units: Range, homes: Range, target: float, cut: float) -> float:
    """The cut with which the homes add up to ``target``, looked for from ``cut``.

    The sum never grows with the cut, and it falls in straight stretches. Newton's method gets to the answer in one step
    from the stretch where it is. A step that leaves the interval where the answer has to be becomes the middle of it.
    """
    left, right = np.min(asked - units[1]) - 1.0, np.max(asked - units[0]) + 1.0
    for _ in range(MOST_STEPS):
        total, falling, rising = _total(asked, units, homes, cut)
        over = total - target
        if abs(over) <= CLOSE_KW:
            break
        if over > 0.0:
            left, following = max(left, cut), falling
        else:
            right, following = min(right, cut), rising
        if following > 0:
            cut += over / following
        if following == 0 or not left < cut < right:
            cut = 0.5 * (left + right)
    return cut


@jit
def _nearest(asked: Floats, units: Range, homes: Range, community: tuple[float, float], power: Floats) -> None:
    """Write in ``power`` [B, U] what fits and is nearest to ``asked``. If nothing fits, the units go as far as they can."""
    low, high = units
    count = asked.shape[0]
    least, most = np.empty(count), np.empty(count)  # what each home can add up to inside its limits
    for b in range(count):
        bottom, top = low[b].sum(), high[b].sum()
        most[b] = min(max(homes[1][b], bottom), top)
        least[b] = min(max(homes[0][b], bottom), most[b])
    total = _total(asked, units, (least, most), 0.0)[0]
    target = min(max(total, community[0]), community[1])
    target = min(max(target, least.sum()), most.sum())
    common = _search(asked, units, (least, most), target, 0.0) if target != total else 0.0
    alone = np.array([-np.inf]), np.array([np.inf])  # a home without its limits
    for b in range(count):
        home = slice(b, b + 1)
        total = _total(asked[home], (low[home], high[home]), alone, common)[0]
        target = min(max(total, least[b]), most[b])
        cut = _search(asked[home], (low[home], high[home]), alone, target, common) if target != total else common
        for i in range(asked.shape[1]):
            power[b, i] = min(max(asked[b, i] - cut, low[b, i]), high[b, i])


@jit
def _in_time(
    asked: Floats, units: Range, homes: Range, community: tuple[float, float], deadline_low: Floats, power: Floats
) -> None:
    """The nearest power that also keeps to the deadlines. What does not fit of them is given up, and not a watt more."""
    low, high = units
    floor, late = low.copy(), False
    for b in range(deadline_low.shape[0]):
        for d in range(deadline_low.shape[1]):
            floor[b, 1 + d] = min(max(deadline_low[b, d], low[b, 1 + d]), high[b, 1 + d])
            late = late or floor[b, 1 + d] > low[b, 1 + d]
    if late:
        _nearest(floor, units, homes, community, power)
        floor = np.minimum(floor, power)
    _nearest(asked, (floor, high), homes, community, power)


@jit
def _excess(power: Floats, homes: Range, community: tuple[float, float]) -> float:
    """Power that would have to change for homes and community to respect their limits, as ``boxes.excess_kw`` counts it."""
    total, of_homes = 0.0, 0.0
    for b in range(power.shape[0]):
        home = power[b].sum()
        of_homes += max(homes[0][b] - home, home - homes[1][b], 0.0)
        total += home
    return max(of_homes, community[0] - total, total - community[1])


@jit
def _weakest(power: Floats, least_kw: Floats) -> tuple[int, int]:
    """Home and device with the smallest power among those that have some and would not start with it, or (-1, -1)."""
    found, smallest = (-1, -1), np.inf
    for b in range(least_kw.shape[0]):
        for d in range(least_kw.shape[1]):
            if ROUNDING_KW < power[b, 1 + d] < min(least_kw[b, d] - ROUNDING_KW, smallest):
                found, smallest = (b, d), power[b, 1 + d]
    return found


@jit
def _settle(
    asked: Floats,
    units: Range,
    homes: Range,
    community: tuple[float, float],
    deadline_low: Floats,
    least_kw: Floats,
    power: Floats,
) -> None:
    """One community. A charger that would be left below its least power stops, and the others share its room.

    One at a time, the weakest first: often the next one can start with what that one leaves. If the homes have to consume
    and stopping it leaves them short, it takes its least power instead.
    """
    low, high = units
    _in_time(asked, units, homes, community, deadline_low, power)
    while True:
        b, d = _weakest(power, least_kw)
        if b < 0:
            return
        i = 1 + d
        bottom, top, start = low[b, i], high[b, i], least_kw[b, d]
        high[b, i] = 0.0
        _in_time(asked, units, homes, community, deadline_low, power)
        short = _excess(power, homes, community)
        if short > ROUNDING_KW and start <= top:
            low[b, i], high[b, i] = start, top
            _in_time(asked, units, homes, community, deadline_low, power)
            if _excess(power, homes, community) > short - ROUNDING_KW:
                low[b, i], high[b, i] = bottom, 0.0
                _in_time(asked, units, homes, community, deadline_low, power)


@jit
def nearest(
    asked: Floats, units: Range, homes: Range, community: Range, deadline_low: Floats, least_kw: Floats
) -> tuple[Floats, Floats]:
    """Power [N, B, U] and excess [N] of every community. Only the limits of the homes and of the community may be infinite."""
    power, excess = np.empty_like(asked), np.empty(asked.shape[0])
    for n in range(asked.shape[0]):
        of_units = units[0][n].copy(), units[1][n].copy()
        of_homes, of_community = (homes[0][n], homes[1][n]), (community[0][n], community[1][n])
        _settle(asked[n], of_units, of_homes, of_community, deadline_low[n], least_kw[n], power[n])
        beyond = _excess(power[n], of_homes, of_community)
        excess[n] = beyond if beyond > ROUNDING_KW else 0.0
    return power, excess
