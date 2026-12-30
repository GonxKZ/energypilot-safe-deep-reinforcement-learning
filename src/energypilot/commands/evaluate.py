"""``energypilot evaluate``: the same scenarios for every control and bound of a configuration, and what each one costs."""

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Self

import polars as pl
import typer
from pydantic import NonNegativeInt, model_validator

from energypilot.config import load, offered_by, runs_folder
from energypilot.contracts.control import Controller, Forecaster, ForecasterFactory, Oracle
from energypilot.contracts.safety import SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.controllers.follow import Follow
from energypilot.outcomes.bill import bill
from energypilot.outcomes.budgets import Budgets, ServiceBudgets
from energypilot.registry import Choice, Settings
from energypilot.runs import recorded, write_whole

SCENARIOS, FORECASTING = "energypilot.scenarios", "energypilot.forecasting"
CONTROLLERS, ORACLES, SAFETY = "energypilot.controllers", "energypilot.oracles", "energypilot.safety"
HOURS_OF_A_WEEK = 168


class Evaluation(Settings):
    scenario: Annotated[Choice, offered_by(SCENARIOS)]
    forecaster: Annotated[Choice, offered_by(FORECASTING)]
    controllers: tuple[Annotated[Choice, offered_by(CONTROLLERS)], ...] = ()
    oracles: tuple[Annotated[Choice, offered_by(ORACLES)], ...] = ()  # bounds: their plans are followed
    safety: Annotated[Choice, offered_by(SAFETY)]
    fallback: Annotated[Choice, offered_by(CONTROLLERS)] | None = None  # who decides when the safety layer asks for it
    seed: NonNegativeInt = 0

    @model_validator(mode="after")
    def _makes_sense(self) -> Self:
        if not self.controllers and not self.oracles:
            raise ValueError("there is nobody to play: write some controllers or oracles")
        for name, times in Counter(labels(self)).items():
            if times > 1:
                raise ValueError(f"{name!r} is written twice")
        if self.fallback is None and _layer(self).needs_fallback:
            raise ValueError(f"the safety layer {self.safety.name!r} needs a control in fallback")
        return self


CONFIGS = {"budgets.yaml": Budgets, "demo.yaml": Evaluation, "evaluation/*.yaml": Evaluation}


def labels(config: Evaluation) -> list[str]:
    """Names of the rivals in the tables: controls first, then bounds, with the settings that are not the usual ones."""
    controls = [_label(choice, CONTROLLERS) for choice in config.controllers]
    return controls + [_label(choice, ORACLES) for choice in config.oracles]


def _label(choice: Choice, package: str) -> str:
    settings = choice.component(package).settings.model_validate(choice.settings)
    changed = [f"{key}={value}" for key, value in settings.model_dump(mode="json", exclude_defaults=True).items()]
    return f"{choice.name} ({', '.join(changed)})" if changed else choice.name


def evaluate(config: Evaluation, bank: ScenarioBank) -> pl.DataFrame:
    """One row for each rival, scenario and indicator, always per home and week."""
    controls = zip(labels(config), _rivals(config, bank), strict=True)
    return pl.concat([_score(_play(config, bank, control), bank, name, config.seed) for name, control in controls])


def _rivals(config: Evaluation, bank: ScenarioBank) -> Iterator[Controller]:
    for choice in config.controllers:
        yield choice.make(CONTROLLERS)
    for choice in config.oracles:
        oracle: Oracle = choice.make(ORACLES)
        yield Follow(oracle.solve(bank), oracle.name)


def _play(config: Evaluation, bank: ScenarioBank, control: Controller) -> StepRecord:
    # Numba takes a while to load, and `energypilot --help` does not need it.
    from energypilot.simulation.batch import BatchSimulator
    from energypilot.simulation.episode import run_episodes

    simulator = BatchSimulator(bank, _forecaster(config, bank), len(bank.ids))
    fallback = config.fallback.make(CONTROLLERS) if config.fallback else None
    return run_episodes(simulator, control, _layer(config), fallback=fallback, seed=config.seed)


def _forecaster(config: Evaluation, bank: ScenarioBank) -> Forecaster:
    factory: ForecasterFactory = config.forecaster.make(FORECASTING)
    return factory(bank)


def _layer(config: Evaluation) -> SafetyLayer:
    layer: SafetyLayer = config.safety.make(SAFETY)
    return layer


def _score(trace: StepRecord, bank: ScenarioBank, method: str, seed: int) -> pl.DataFrame:
    budgets = ServiceBudgets()
    used = budgets.costs(trace).sum(0)
    totals = {"cost": bill(trace, bank)} | {name: used[..., i] for i, name in enumerate(budgets.names)}
    weeks = trace.flows.live.sum(0) * bank.step_hours / HOURS_OF_A_WEEK
    return pl.DataFrame(
        {
            "method": method,
            "seed": seed,
            "scenario": bank.ids[g],
            "community": "+".join(bank.homes[g]),
            "block": bank.blocks[g],
            "metric": metric,
            "value": float(of_homes[g].mean() / weeks[g]),
        }
        for metric, of_homes in totals.items()
        for g in range(len(bank.ids))
    )


def table(config: Evaluation, bank: ScenarioBank, scores: pl.DataFrame) -> str:
    """The means over the scenarios, to be read in a terminal."""
    means = scores.group_by("method", "metric", maintain_order=True).agg(pl.col("value").mean())
    wide = means.pivot("metric", index="method", values="value", maintain_order=True)
    bounds = labels(config)[len(config.controllers) :]
    names = [f"{method} *" if method in bounds else method for method in wide["method"]]
    width = max(len(name) for name in names) + 2
    lines = [
        *_described(config, bank),
        "",
        " " * width + "".join(f"{metric:>13}" for metric in wide.columns[1:]),
        *(
            f"{name:<{width}}" + "".join(f"{value:13.2f}" for value in row[1:])
            for name, row in zip(names, wide.rows(), strict=True)
        ),
        "",
        "Means per home and week:",
        "  cost         energy, wear and peak, less what the battery keeps, in no currency",
        "  service_kwh  energy that cars, appliances and homes missed",
        "  request_kwh  energy asked for above the limits of the connection",
    ]
    if bounds:
        lines.append("* It knows the future: a bound to compare with, not a rival.")
    return "\n".join(lines)


def _described(config: Evaluation, bank: ScenarioBank) -> list[str]:
    days = float((bank.last_row - bank.first_row).mean()) * bank.step_hours / 24
    warning = "" if _forecaster(config, bank).causal else ", which knows the future"
    return [
        f"{bank.name}: {_many(len(bank.ids), 'scenario')} of {_many(days, 'day')}, {_many(len(bank.homes[0]), 'home')} each",
        f"forecast {config.forecaster.name}{warning}; safety layer {config.safety.name}; seed {config.seed}",
    ]


def _many(number: float, thing: str) -> str:
    return f"{number:g} {thing}{'' if number == 1 else 's'}"


def play(config: Evaluation, name: str, runs: Path | None) -> None:
    """Print the table and, if there is a folder for the runs, leave there everything about this one."""
    bank: ScenarioBank = config.scenario.make(SCENARIOS)
    if runs is None:
        typer.echo(table(config, bank, evaluate(config, bank)))
        return
    with recorded(name, config, runs, seeds=[config.seed], banks=[bank]) as folder:
        scores = evaluate(config, bank)
        write_whole(folder / "scores.parquet", scores.write_parquet)
    typer.echo(f"{table(config, bank, scores)}\n\nSaved in {folder}")
    # Git was asked before writing anything. Now the folder of the run could be a change by itself.
    if json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["clean"] is False:
        typer.echo("The code has changes without a commit, so this run cannot be published.")


def register(app: typer.Typer) -> None:
    @app.command("evaluate")
    def command(
        config: Annotated[Path, typer.Option(help="File with the scenario, the controls and the safety layer.")],
        output: Annotated[
            Path | None, typer.Option(help="Where to leave the run. By default, $ENERGYPILOT_RUNS or runs.")
        ] = None,
    ) -> None:
        """Compare the controls of a configuration. All of them play the same scenarios, and a table says what each one costs."""
        play(load(config, Evaluation), "evaluate", output or runs_folder())
