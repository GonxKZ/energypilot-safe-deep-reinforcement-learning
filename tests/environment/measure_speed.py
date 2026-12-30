"""How fast communities of four homes go in the environment of a learner, and how fast in CityLearn.

It is not a test: the numbers belong to the computer that prints them. Run it from the root of the repository:

    uv run --no-sync python -m tests.environment.measure_speed

The time is the one of the processor, in one thread and without the turns that other programs take. The speed of its clock
goes next to it, because on a laptop it changes the result by several times.
"""

import sys
from collections.abc import Callable
from math import nan
from time import process_time

import numpy as np
import torch

from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Simulator, Start
from energypilot.environment.windows import EnvironmentSettings, build_environment
from energypilot.forecasting.persistence import Persistence
from energypilot.judge.simulator import CityLearnSimulator
from energypilot.provenance import Pace
from energypilot.simulation.episode import play_row
from tests.contracts.pieces import boxes, community, rule, simulate


def measured(what: str, communities: int, rows: int, play: Callable[[], object]) -> str:
    play()  # the first row may have to compile something
    with Pace(every_s=0.2) as pace:
        begin = process_time()
        for _ in range(rows):
            play()
        spent = process_time() - begin
    return f"{what:36s}{communities:6d}{1e3 * spent / rows:12.2f}{communities * rows / spent:14,.0f}{pace.mean_ghz or nan:8.2f}"


def learning(bank: ScenarioBank, communities: int) -> list[str]:
    """Proposals at random. A policy also needs an observation of every row, and here it is made on the processor."""
    settings = EnvironmentSettings()
    env = build_environment(settings, bank, Persistence(bank), seeds=range(communities // settings.communities))
    proposal = 2 * torch.rand(communities, 4, len(env.codec.names), generator=torch.Generator().manual_seed(0)) - 1
    return [
        measured("environment", communities, 400, lambda: env.step(proposal)),
        measured("environment and observation", communities, 400, lambda: env.observer.encode(env.step(proposal).after)),
    ]


def judging(what: str, simulator: Simulator, rows: int) -> str:
    """The loop of an evaluation, one community alone."""
    control, layer = rule("self-consumption"), boxes()
    simulator.place(np.array([0]), Start(scenario=np.array([0])))
    return measured(what, 1, rows, lambda: play_row(simulator, view := simulator.view(), control.act(view), layer))


def main() -> None:
    torch.set_num_threads(1)
    bank, alone = community(scenarios=64, homes=4, days=14), community(scenarios=1, homes=4, days=30)
    lines = [f"{'':36s}{'copies':>6s}{'ms a row':>12s}{'rows a second':>14s}{'GHz':>8s}"]
    lines += [line for communities in (240, 480) for line in learning(bank, communities)]
    lines += [judging("kernel, in an evaluation", simulate(alone), 400)]
    lines += [judging("CityLearn, in an evaluation", CityLearnSimulator(alone, Persistence(alone), 1), 400)]
    sys.stdout.write("\n".join([*lines, ""]))


if __name__ == "__main__":
    main()
