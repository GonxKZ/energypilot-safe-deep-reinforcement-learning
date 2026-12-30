"""How long a row takes in the safety layers, by batch size, with nothing to correct and with every limit in the way.

It is not a test: the numbers belong to the computer that prints them. Run it from the root of the repository:

    uv run --no-sync python -m tests.safety.measure_times
"""

import sys
from collections.abc import Callable
from dataclasses import replace
from time import thread_time

import numpy as np
from pydantic import JsonValue

from energypilot.contracts.control import Order, View
from energypilot.contracts.safety import SafetyCase, SafetyLayer
from energypilot.contracts.simulation import Start
from energypilot.registry import Choice
from energypilot.safety.projection import project
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import play_row
from tests.contracts.pieces import boxes, community, simulate

BATCHES = (60, 480, 960)
REPEATS = 300
WATCHFUL: dict[str, JsonValue] = {  # what takes some counting
    "deadline": True,
    "budgets": {"service_kwh": 0.25, "request_kwh": 1.0},
    "usual_interventions": 0.05,
}


def median_ms(*works: Callable[[], object]) -> list[float]:
    """What each work keeps the processor busy. They take turns, so that anything else that is running disturbs all of them."""
    taken = np.empty((1 + REPEATS, len(works)))
    for times in taken:
        for i, work in enumerate(works):
            begin = thread_time()
            work()
            times[i] = thread_time() - begin
    return [1e3 * float(seconds) for seconds in np.median(taken[1:], axis=0)]  # in the first one, numba may have to compile


def placed(copies: int) -> BatchSimulator:
    """Communities of four homes with the limits of the main scenario, each at an hour of its own."""
    simulator = simulate(community(scenarios=12, homes=4, days=30), copies=copies)
    rows = 24 + np.random.default_rng(0).integers(0, 24 * 14, copies)
    simulator.place(np.arange(copies), Start(scenario=np.arange(copies) % 12, row=rows))
    return simulator


def everything(view: View, share: float) -> Order:
    """Batteries and devices at that share of their power, all at once."""
    power = share * view.batteries.power_kw
    return Order(
        battery_low_kw=power,
        battery_high_kw=power,
        device_kw=share * view.devices.import_kw,
        trusted=np.ones(view.row.size, np.bool_),
    )


def measure(copies: int, *, crowded: bool) -> str:
    """A line of the table. When it is ``crowded``, everything is asked for at once and every device is in its last hour."""
    simulator, plain = placed(copies), boxes()
    view, limits = simulator.view(), simulator.limits()
    order = everything(view, 1.0 if crowded else 0.0)
    if crowded:
        limits = replace(limits, deadline_low_kw=limits.unit_high_kw[..., 1:])
    asked = simulator.request(order)
    case = SafetyCase(view=view, order=order, requested_kw=asked, fallback_kw=asked, limits=limits)
    least = view.devices.least_kw
    shield: SafetyLayer = Choice(name="shield", settings=WATCHFUL).make("energypilot.safety")
    shield.reset(np.arange(copies))
    watched = play_row(placed(copies), view, order, shield)
    moved = float((shield.rule(case).distance_kw > 0).mean())

    def guard() -> None:
        shield.rule(case)
        shield.observe(watched)

    times = median_ms(
        lambda: project(asked, limits, deadline=False, least_kw=least),
        lambda: project(asked, limits, deadline=True, least_kw=least),
        guard,
        lambda: play_row(simulator, simulator.view(), order, plain),
    )
    return "".join([f"{copies:12d}{moved:12.0%}", *(f"{ms:12.3f}" for ms in times)])


def main() -> None:
    titles = ("communities", "corrected", "projection", "deadlines", "shield", "simulator")
    lines = ["".join(f"{title:>12s}" for title in titles)]
    lines += [measure(copies, crowded=crowded) for crowded in (False, True) for copies in BATCHES]
    sys.stdout.write("\n".join([*lines, "Median milliseconds of processor for the whole batch, in one thread.", ""]))


if __name__ == "__main__":
    main()
