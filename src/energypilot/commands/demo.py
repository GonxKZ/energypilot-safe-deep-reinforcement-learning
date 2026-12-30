"""``energypilot demo``: an invented community and the two simplest rules, on any machine and in less than a minute."""

from pathlib import Path
from typing import Annotated

import typer

from energypilot.commands.evaluate import Evaluation, play
from energypilot.config import load
from energypilot.registry import Choice


def usual() -> Evaluation:
    """The same as ``configs/demo.yaml``, because an installed package has no such folder."""
    return Evaluation(
        scenario=Choice(name="synthetic", settings={"scenarios": 4, "days": 7}),
        forecaster=Choice(name="persistence"),
        controllers=(Choice(name="idle"), Choice(name="self-consumption")),
        safety=Choice(name="boxes"),
    )


def register(app: typer.Typer) -> None:
    @app.command("demo")
    def command(
        config: Annotated[Path | None, typer.Option(help="Another evaluation to play, like configs/demo.yaml.")] = None,
        output: Annotated[Path | None, typer.Option(help="Where to leave the run. By default, nothing is written.")] = None,
    ) -> None:
        """Compare two rules in an invented community. It needs no data, no network and no graphics card."""
        play(load(config, Evaluation) if config else usual(), "demo", output)
