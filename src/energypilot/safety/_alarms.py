"""The alarms of the episode that every copy is living."""

from itertools import chain
from typing import Literal

import numpy as np

from energypilot.contracts.arrays import Bools, Floats, Ints
from energypilot.contracts.safety import Alarm
from energypilot.contracts.simulation import Flows

WATT = 1e-3  # in kW. Nobody is told about less than this


class AlarmLog:
    """What counts leaves an alarm in every row. A warning or a change of command, only when it begins."""

    def __init__(self) -> None:
        self._alarms: list[list[Alarm]] = []
        self._lasting: dict[str, Bools] = {}

    @property
    def alarms(self) -> tuple[Alarm, ...]:
        return tuple(chain.from_iterable(self._alarms))

    def reset(self, copies: Ints) -> None:
        if copies.max(initial=-1) >= len(self._alarms):  # more copies than ever: all of them begin
            self._alarms = [[] for _ in range(copies.max() + 1)]
            self._lasting = {}
        for n in copies:
            self._alarms[n] = []
        for lasting in self._lasting.values():
            lasting[copies] = False

    def watch(
        self,
        flows: Flows,
        signal: str,
        effect: Literal["count", "warn", "fallback"],
        value: Floats | Ints | Bools,
        threshold: Floats | float,
    ) -> Bools:
        """Copies [N] whose ``value`` is above the threshold in this row, with their alarm. One that has finished has none."""
        over = flows.live & (value > threshold)
        del self._alarms[over.size :]  # copies of an earlier run that had more
        lasting = self._lasting.setdefault(signal, np.zeros(len(self._alarms), np.bool_))[: over.size]
        begins = over if effect == "count" else over & ~lasting
        lasting[:] = over
        limits = np.broadcast_to(threshold, over.shape)
        for n in np.flatnonzero(begins):
            self._alarms[n].append(
                Alarm(
                    signal=signal,
                    copy=int(n),
                    row=int(flows.row[n]),
                    value=float(value[n]),
                    threshold=float(limits[n]),
                    effect=effect,
                )
            )
        return over
