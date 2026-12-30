"""``energypilot report``: the results as people read them, in the tables of the documents and in a page."""

from pathlib import Path
from typing import Annotated

import typer

from energypilot.config import ConfigError, load
from energypilot.registry import Settings
from energypilot.reports import ReportError

# Without the word ``type``: Typer does not look inside an alias made with it, and the help would lose these texts.
Config = Annotated[Path | None, typer.Option(help="File with the title, the runs and the documents, to not write them here.")]
Folder = Annotated[Path | None, typer.Option(help="Folder with the documents and results/. By default, the one where it runs.")]


class Report(Settings):
    """What the file of ``--config`` says."""

    title: str = "Comparación de controles"  # of the page
    runs: tuple[str, ...] = ()  # folders of evaluate, one for each condition
    documents: tuple[str, ...] = ("*.md", "docs/**/*.md")  # patterns, inside the folder


CONFIGS = {"reports/*.yaml": Report}


def documents(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    """The files to read. None at all is an error: a check that has nothing to read would always pass."""
    found = sorted({file for pattern in patterns for file in root.glob(pattern) if file.is_file()})
    if not found:
        raise ReportError(f"{root}: there is no document called {' or '.join(patterns)}")
    return found


def register(app: typer.Typer) -> None:
    report = typer.Typer(help="Write the results in the documents or in a page, and check them.", no_args_is_help=True)
    app.add_typer(report, name="report")

    @report.command("tables")
    def tables(config: Config = None, output: Folder = None) -> None:
        """Write the tables of the documents again, from the files of results that their marks name."""
        from energypilot.reports.tables import refresh

        root = output or Path()
        written = refresh(root, documents(root, _asked(config).documents))
        for document in written:
            typer.echo(f"{document}: written")
        if not written:
            typer.echo("Every table was up to date.")

    @report.command("check")
    def check(config: Config = None, output: Folder = None) -> None:
        """Compare the tables of the documents with their files of results. It ends with 1 if one digit is different."""
        from energypilot.reports.tables import differences

        root = output or Path()
        read = documents(root, _asked(config).documents)
        if found := differences(root, read):
            raise ReportError("\n".join([*found, "To put it right: energypilot report tables"]))
        typer.echo(f"Every table says the same as its results. Documents read: {len(read)}")

    @report.command("html")
    def html(
        runs: Annotated[
            list[Path] | None, typer.Argument(metavar="[RUN]...", help="Folders of evaluate, one for each condition.")
        ] = None,
        config: Config = None,
        output: Annotated[
            Path | None, typer.Option(help="File to write. By default, report.html in the folder of the first run.")
        ] = None,
    ) -> None:
        """Write a page that opens without a network: who complies, what each control costs and a week of example."""
        from energypilot.reports.page import page
        from energypilot.reports.run import read_run
        from energypilot.runs import write_whole

        asked = _asked(config)
        folders = runs or [Path(run) for run in asked.runs]
        if not folders:
            raise ConfigError("say which runs to tell, after the command or in the file of --config")
        text = page(asked.title, [read_run(folder) for folder in folders])
        file = output or folders[0] / "report.html"
        write_whole(file, lambda draft: draft.write_text(text, encoding="utf-8"))
        typer.echo(f"Written in {file}")


def _asked(config: Path | None) -> Report:
    return load(config, Report) if config else Report()
