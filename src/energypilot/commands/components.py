"""``energypilot components``: what can be written in a configuration."""

from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import JsonValue

from energypilot.commands.evaluate import Evaluation, candidates
from energypilot.config import load
from energypilot.registry import Component, Settings, catalog
from energypilot.runs import write_json

REQUIRED = "?"

type Row = tuple[str, str, dict[str, JsonValue]]  # folder, name and settings


def available() -> list[Row]:
    """Every component, with the settings it has if nobody writes them."""
    return [(folder, name, _defaults(one)) for folder, offered in catalog().items() for name, one in sorted(offered.items())]


def _defaults(component: Component[Settings, Any]) -> dict[str, JsonValue]:
    fields = component.settings.model_fields
    usual = component.settings.model_construct().model_dump(mode="json", warnings=False)
    return {name: REQUIRED if field.is_required() else usual[name] for name, field in fields.items()}


def used(config: Evaluation) -> list[Row]:
    """The components of an evaluation, with all their settings, also those that only one of its controls has."""
    everybody = candidates(config)
    chosen = [
        ("scenarios", config.scenario),
        *(("forecasting", one.forecaster) for one in everybody),
        *(("oracles" if one.oracle else "controllers", one.control) for one in everybody),
        *(("safety", one.safety) for one in everybody),
        *(("controllers", one.fallback) for one in everybody if one.fallback),
    ]
    rows: list[Row] = [(folder, choice.name, choice.settings) for folder, choice in chosen]
    return [row for i, row in enumerate(rows) if row not in rows[:i]]


def register(app: typer.Typer) -> None:
    @app.command("components")
    def command(
        config: Annotated[Path | None, typer.Option(help="Tell only what this evaluation uses, with its settings.")] = None,
        output: Annotated[Path | None, typer.Option(help="Folder where the list is also left, in components.json.")] = None,
    ) -> None:
        """List what a configuration can name. After each name come its usual settings, with ? if one is required."""
        rows = used(load(config, Evaluation)) if config else available()
        columns = [max(len(row[i]) for row in rows) + 2 for i in range(2)]
        for folder, name, settings in rows:
            told = " ".join(f"{key}={'none' if value is None else value}" for key, value in settings.items())
            typer.echo(f"{folder:<{columns[0]}}{name:<{columns[1]}}{told}".rstrip())
        if output:
            output.mkdir(parents=True, exist_ok=True)
            saved: list[JsonValue] = [{"folder": folder, "name": name, "settings": settings} for folder, name, settings in rows]
            write_json(output / "components.json", saved)
