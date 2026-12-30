"""``python -m energypilot.estimation results/estimation/24h-20`` repeats an exam of the estimators and writes its results."""

from pathlib import Path
from typing import Annotated

import typer


def main(
    folder: Annotated[Path, typer.Argument(help="Where the results go.")],
    rows: Annotated[int, typer.Option(help="Hours of a window: 24 or 168.")] = 24,
    tries: Annotated[float, typer.Option(help="How often the control of the record does anything at all.")] = 0.2,
    repetitions: Annotated[int, typer.Option(help="Records, each with its own days.")] = 20,
    device: Annotated[str, typer.Option(help="Where the networks learn: cpu or cuda.")] = "cpu",
) -> None:
    """Ask every estimator what eight policies are worth, in a small problem where the truth can be computed."""
    from energypilot.estimation._exam import ExamSettings, examine

    examine(ExamSettings(rows=rows, tries=tries, repetitions=repetitions), folder, where=device, tell=typer.echo)


if __name__ == "__main__":
    typer.run(main)
