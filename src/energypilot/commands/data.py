"""``energypilot data``: bring what others published, each source to its folder, and check that nobody has changed it."""

import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer
from pydantic import Field

from energypilot.config import ConfigError, data_folder, load, offered_by
from energypilot.registry import Choice, Settings, discover
from energypilot.sources.base import DamagedData, Source

SOURCES = "energypilot.sources"
MOST_TOLD = 5  # wrong files of a source that are named one by one

Names = Annotated[list[str] | None, typer.Argument(metavar="SOURCE", help="Only these sources. By default, all.")]
Config = Annotated[Path | None, typer.Option(help="File that names them, like: sources: [{ name: citylearn-2022 }].")]
Output = Annotated[Path | None, typer.Option(help="Folder of the data. By default, $ENERGYPILOT_DATA or data.")]


class Needed(Settings):
    """What the file of ``--config`` says."""

    sources: Annotated[tuple[Annotated[Choice, offered_by(SOURCES)], ...], Field(min_length=1)]


def chosen(names: Sequence[str], config: Path | None) -> dict[str, Source]:
    """The sources by name: those of the command, those of the file or, if nobody says which, every one that there is."""
    if names and config:
        raise ConfigError("write the sources after the command or in the file of --config, not in both")
    of_command = (Choice(name=name) for name in names or sorted(discover(SOURCES)))
    choices = load(config, Needed).sources if config else of_command
    try:
        return {choice.name: choice.make(SOURCES) for choice in choices}
    except ValueError as error:
        raise ConfigError(str(error)) from error


def register(app: typer.Typer) -> None:
    data = typer.Typer(help="Bring the data that others published and check them.", no_args_is_help=True)
    app.add_typer(data, name="data")

    @data.command("fetch")
    def fetch(sources: Names = None, config: Config = None, output: Output = None) -> None:
        """Download each source to its own folder. What is already there and is right is not asked for again."""
        for name, source in chosen(sources or (), config).items():
            folder = (output or data_folder()) / name
            size = sum(file.size for file in source.files) / 1e6
            typer.echo(f"{name}: {_files(len(source.files))}, {size:.1f} MB, to {folder}")
            source.fetch(folder)
            typer.echo(f"  licence  {source.license}\n  to cite  {source.citation}")

    @data.command("verify")
    def verify(sources: Names = None, config: Config = None, output: Output = None) -> None:
        """Check that the files are the published ones, by their SHA-256. It needs no network."""
        faults: dict[str, list[str]] = {}
        for name, source in chosen(sources or (), config).items():
            folder = (output or data_folder()) / name
            found = source.verify(folder)
            if found:
                faults[name] = [*found[:MOST_TOLD], *_and_more(len(found) - MOST_TOLD, folder)]
            else:
                typer.echo(f"{name}: {_files(len(source.files))} in {folder}, as published")
        if faults:
            remedy = shlex.join(["energypilot", "data", "fetch", *faults, *(["--output", str(output)] if output else [])])
            told = [fault for of_source in faults.values() for fault in of_source]
            raise DamagedData("\n".join([*told, f"To put it right: {remedy}"]))


def _files(number: int) -> str:
    return f"{number} file{'' if number == 1 else 's'}"


def _and_more(number: int, folder: Path) -> list[str]:
    return [f"and {number} more {'file' if number == 1 else 'files'} of {folder}"] if number > 0 else []
