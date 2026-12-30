"""The program ``energypilot``. Its commands are the modules of ``commands``: a new file there is a new command."""

import importlib
import pkgutil
import sys
from typing import NoReturn

import typer

from energypilot import commands
from energypilot.config import ConfigError
from energypilot.registry import ComponentError, MissingData
from energypilot.reports import ReportError


def main() -> None:
    """Exit codes: 0 if all went well, 2 if the command or its configuration are wrong and 1 for any other failure."""
    app = typer.Typer(
        help="Compare controls for simulated energy communities.",
        no_args_is_help=True,
        add_completion=False,
        rich_markup_mode=None,  # plain text: with colours, the same help would read differently in a terminal and in a log
        pretty_exceptions_enable=False,
    )
    for module in pkgutil.iter_modules(commands.__path__):
        if not module.name.startswith("_"):  # what several commands share, as in the folders of components
            importlib.import_module(f"{commands.__name__}.{module.name}").register(app)
    try:
        app()
    except ConfigError as error:
        _stop(error, 2)
    except (ComponentError, MissingData, ReportError, OSError) as error:
        _stop(error, 1)


def _stop(error: Exception, code: int) -> NoReturn:
    # The message may quote a file that somebody else wrote, and a terminal obeys some characters.
    told = "".join(letter if letter.isprintable() or letter == "\n" else ascii(letter)[1:-1] for letter in str(error))
    typer.echo(f"error: {told}", err=True)
    sys.exit(code)
