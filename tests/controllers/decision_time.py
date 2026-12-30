"""How long the predictive control takes to decide: ``uv run --no-sync python -m tests.controllers.decision_time``.

One community of four homes, each with a car and an appliance, during a week. A decision looks 24 rows ahead in steps of an
hour, and 96 in steps of a quarter. The first one also builds the problem, so it is told apart. The time is the one of the
processor, without the turns that other programs take, and the clock says how fast the processor was going.
"""

from pathlib import Path
from time import process_time

import numpy as np
import typer

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Controller, Order, View
from energypilot.simulation.episode import run_episodes
from tests.contracts.pieces import boxes, community, rule, simulate


class Timed:
    def __init__(self, control: Controller) -> None:
        self.name, self.causal, self._control = control.name, control.causal, control
        self.spent_ms: list[float] = []
        self.clock_mhz: list[float] = []

    def reset(self, copies: Ints, seed: int) -> None:
        self._control.reset(copies, seed)

    def act(self, view: View) -> Order:
        before = process_time()
        order = self._control.act(view)
        self.spent_ms.append(1000 * (process_time() - before))
        self.clock_mhz.append(float(np.median([float(speed) for speed in told("cpu MHz")])))
        return order


def told(name: str) -> list[str]:
    """What Linux says of every core of the processor."""
    lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    return [line.partition(":")[2].strip() for line in lines if line.startswith(name)]


def main() -> None:
    typer.echo(told("model name")[0])
    for minutes in (60, 15):
        control = Timed(rule("mpc"))
        run_episodes(simulate(community(scenarios=1, homes=4, days=7, step_minutes=minutes)), control, boxes())
        first, *rest = control.spent_ms
        typer.echo(
            f"{24 * 60 // minutes} rows, {len(rest)} decisions: median {np.median(rest):.1f} ms, 95 % of them under "
            f"{np.percentile(rest, 95):.1f} ms, the first one {first:.0f} ms; clock {np.median(control.clock_mhz):.0f} MHz"
        )


if __name__ == "__main__":
    main()
