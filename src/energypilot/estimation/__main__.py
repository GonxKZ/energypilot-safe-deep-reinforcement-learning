"""``python -m energypilot.estimation results/estimation/24h-20`` sits an exam of the estimators and writes what came out."""

from pathlib import Path
from typing import Annotated, Literal

import typer


def main(
    folder: Annotated[Path, typer.Argument(help="Where the results go.")],
    days: Annotated[int, typer.Option(min=1, help="How many a window has.")] = 1,
    tries: Annotated[float, typer.Option(min=0.01, max=1, help="How often the control of the record does anything.")] = 0.2,
    repetitions: Annotated[int, typer.Option(min=1, help="Records, each with its own days.")] = 20,
    seed: Annotated[int, typer.Option(min=0, help="It decides the days and what everybody tries.")] = 0,
    device: Annotated[Literal["cpu", "cuda"], typer.Option(help="Where the networks learn.")] = "cpu",
) -> None:
    """Ask every estimator what eight policies are worth, in a small problem where the truth can be computed."""
    from energypilot.estimation._exam import ExamSettings, examine

    settings = ExamSettings(rows=24 * days, tries=tries, repetitions=repetitions, seed=seed)
    examine(settings, folder, where=device, tell=typer.echo)


if __name__ == "__main__":
    typer.run(main)
