"""Limits written by hand, for the tests of the projection that have to know every number."""

from math import inf
from typing import Any

import numpy as np

from energypilot.contracts.safety import PowerLimits


def room(
    *,
    homes: int = 1,
    low: Any = -3.0,
    high: Any = 5.0,
    home: tuple[Any, Any] = (-inf, inf),
    community: tuple[float, float] = (-inf, inf),
    deadline: Any = 0.0,
    units: int = 2,
) -> PowerLimits:
    """One community. Without telling otherwise, each home has two units from -3 to 5 kW, and the connection has no limit."""

    def fill(value: Any, *shape: int) -> Any:
        return np.broadcast_to(np.asarray(value, np.float64), (1, *shape)).copy()

    return PowerLimits(
        unit_low_kw=fill(low, homes, units),
        unit_high_kw=fill(high, homes, units),
        deadline_low_kw=fill(deadline, homes, units - 1),
        home_low_kw=fill(home[0], homes),
        home_high_kw=fill(home[1], homes),
        community_low_kw=fill(community[0]),
        community_high_kw=fill(community[1]),
    )
