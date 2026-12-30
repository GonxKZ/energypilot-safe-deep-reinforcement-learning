"""``energypilot evaluate``: the same scenarios for every control and bound of a configuration, and what each one costs."""

import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated, Any, Self

import polars as pl
import typer
from pydantic import AfterValidator, BeforeValidator, Field, JsonValue, NonNegativeInt, model_validator

from energypilot.config import load, offered_by, runs_folder
from energypilot.contracts.control import ForecasterFactory
from energypilot.contracts.safety import SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.evaluation.candidate import CONTROLLERS, FORECASTING, ORACLES, SAFETY, Candidate
from energypilot.outcomes.budgets import Budgets
from energypilot.registry import Choice, Settings
from energypilot.runs import recorded, write_whole
from energypilot.statistics.compare import Unit
from energypilot.statistics.summary import indicators, summary

SCENARIOS = "energypilot.scenarios"
SHOWN = ("cost", "service_kwh", "request_kwh")


def _different(seeds: tuple[int, ...]) -> tuple[int, ...]:
    if len(set(seeds)) < len(seeds):
        raise ValueError("a seed is written twice")
    return seeds


def _from_file(raw: Any) -> Any:
    return load(Path(raw), Budgets) if isinstance(raw, str) else raw


type Name = Annotated[str, Field(max_length=80, pattern=r"^\P{C}+$")]  # one line that a terminal only prints
type Forecast = Annotated[Choice, offered_by(FORECASTING)]
type Layer = Annotated[Choice, offered_by(SAFETY)]
type Fallback = Annotated[Choice, offered_by(CONTROLLERS)]


class Rival(Choice):
    """A control or an oracle, and what it does not share with the others."""

    method: Name | None = None  # in the tables. By default, the component and the settings that are not the usual ones
    forecaster: Forecast | None = None
    safety: Layer | None = None
    fallback: Fallback | None = None
    seeds: Annotated[tuple[NonNegativeInt, ...], AfterValidator(_different)] = ()  # one for each network of a learned control


class Comparison(Settings):
    """Against whom, and what everybody has to keep. The names are those of the tables."""

    reference: str
    budgets: Annotated[Budgets, BeforeValidator(_from_file)]  # or the file that has them
    plan: str | None = None  # the best one known: what it saves is all that can be saved
    unit: Unit = "block"  # drawn again besides the seeds: stretches of time, or communities if the claim is about new homes


class Evaluation(Settings):
    scenario: Annotated[Choice, offered_by(SCENARIOS)]
    forecaster: Forecast
    controllers: tuple[Annotated[Rival, offered_by(CONTROLLERS)], ...] = ()
    oracles: tuple[Annotated[Rival, offered_by(ORACLES)], ...] = ()  # bounds: their plans are followed
    safety: Layer
    fallback: Fallback | None = None  # who decides when the safety layer asks for it
    seed: NonNegativeInt = 0
    title: Name | None = None  # what a report calls these conditions
    compare: Comparison | None = None

    @model_validator(mode="after")
    def _everybody_can_play(self) -> Self:
        if not self.controllers and not self.oracles:
            raise ValueError("there is nobody to play: write some controllers or oracles")
        everybody = candidates(self)
        for name, times in Counter(one.method for one in everybody).items():
            if times > 1:
                raise ValueError(f"{name!r} is written twice. If they are different, give each one its own method")
        for one in everybody:
            layer: SafetyLayer = one.safety.make(SAFETY)
            if one.fallback is None and layer.needs_fallback:
                raise ValueError(f"the safety layer {one.safety.name!r} needs a control in fallback")
        return self

    @model_validator(mode="after")
    def _the_comparison_names_somebody(self) -> Self:
        names = [one.method for one in candidates(self)]
        asked = self.compare.model_dump(include={"reference", "plan"}, exclude_none=True) if self.compare else {}
        for key, name in asked.items():
            if name not in names:
                raise ValueError(f"compare.{key}: nobody is called {name!r}; there are {', '.join(names)}")
        return self


CONFIGS = {"budgets.yaml": Budgets, "demo.yaml": Evaluation, "evaluation/*.yaml": Evaluation}


def candidates(config: Evaluation) -> list[Candidate]:
    """Who plays, controls first, with what the file says for everybody where it says nothing for one."""
    rivals = [(rival, False) for rival in config.controllers] + [(rival, True) for rival in config.oracles]
    return [
        Candidate(
            method=rival.method or _usual_name(rival, ORACLES if oracle else CONTROLLERS),
            control=Choice(name=rival.name, settings=rival.settings),
            oracle=oracle,
            forecaster=rival.forecaster or config.forecaster,
            safety=rival.safety or config.safety,
            fallback=rival.fallback or config.fallback,
            seeds=rival.seeds or (config.seed,),
        )
        for rival, oracle in rivals
    ]


def _usual_name(rival: Rival, package: str) -> str:
    settings = rival.component(package).settings.from_raw(rival.settings)
    changed = [f"{key}={value}" for key, value in settings.model_dump(mode="json", exclude_defaults=True).items()]
    return f"{rival.name} ({', '.join(changed)})" if changed else rival.name


def bounds(config: Evaluation, bank: ScenarioBank) -> set[str]:
    """Who has seen the future and the others have not: the oracles, and a control with a forecast of its own that has."""
    return {one.method for one in candidates(config) if one.oracle or (one.forecaster != config.forecaster and _knows(one, bank))}


def table(config: Evaluation, bank: ScenarioBank, scores: pl.DataFrame) -> str:
    """The means over the scenarios, to be read in a terminal."""
    means = scores.group_by("method", "metric", maintain_order=True).agg(pl.col("value").mean())
    wide = means.pivot("metric", index="method", values="value", maintain_order=True).select("method", *SHOWN)
    starred = bounds(config, bank)
    names = [_starred(method, method in starred) for method in wide["method"]]
    width = max(len(name) for name in names) + 2
    lines = [
        *_described(config, bank),
        "",
        " " * width + "".join(f"{metric:>13}" for metric in SHOWN),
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
    if starred:
        lines.append("* It knows the future: a bound to compare with, not a rival.")
    return "\n".join(lines)


def _starred(method: str, bound: bool) -> str:
    return f"{method} *" if bound else method


def _described(config: Evaluation, bank: ScenarioBank) -> list[str]:
    days = float((bank.last_row - bank.first_row).mean()) * bank.step_hours / 24
    warning = ", which knows the future" if _knows(config, bank) else ""
    return [
        f"{bank.name}: {_many(len(bank.ids), 'scenario')} of {_many(days, 'day')}, {_many(len(bank.homes[0]), 'home')} each",
        f"forecast {config.forecaster.name}{warning}; safety layer {config.safety.name}; seed {config.seed}",
    ]


def _knows(who: Evaluation | Candidate, bank: ScenarioBank) -> bool:
    """Whether its forecast has looked at what is going to happen."""
    factory: ForecasterFactory = who.forecaster.make(FORECASTING)
    return not factory(bank).causal


def _many(number: float, thing: str) -> str:
    return f"{number:g} {thing}{'' if number == 1 else 's'}"


def verdicts(told: pl.DataFrame, asked: Comparison) -> str:
    """What the comparison says, to be read in a terminal."""
    names = [_starred(method, bound) for method, bound in told.select("method", "bound").iter_rows()]
    width = max(len(name) for name in names) + 2
    lines = [
        f"What each one saves per home and week against {asked.reference}, with its interval of 95 %:",
        "",
        " " * width + f"{'saving':>9}{'from':>9}{'to':>9}{'  of plan' if asked.plan else ''}  complies  verdict",
    ]
    for name, row in zip(names, told.iter_rows(named=True), strict=True):
        interval = f"{'':18}" if row["verdict"] == "reference" else f"{row['low']:z9.2f}{row['high']:z9.2f}"
        place = f"{row['position']:z9.0%}" if asked.plan else ""
        seeds = f"{row['complying']} of {row['seeds']}" if row["seeds"] > 1 else "yes" if row["complies"] else "no"
        lines.append(f"{name:<{width}}{row['gain']:z9.2f}{interval}{place}  {seeds:<8}  {row['verdict']}")
    lines += [
        "",
        f"Complies who misses {asked.budgets.service_kwh:g} kWh of service at most and leaves no excess that could be avoided.",
        "Who does not goes behind who does, whatever it costs.",
    ]
    if told["indicative"].any():
        drawn = "stretches of time" if told["unit"][0] == "block" else "communities"
        lines.append(f"There are few {drawn} to draw again, so the intervals are only a hint.")
    return "\n".join(lines)


def play(config: Evaluation, name: str, runs: Path | None, *, processes: int = 1, copies: int = 64, timing: bool = False) -> None:
    """Print the tables and, if there is a folder for the runs, leave there everything about this one."""
    # Numba takes a while to load, and `energypilot --help` does not need it.
    from energypilot.evaluation.latency import latency
    from energypilot.evaluation.match import match

    bank: ScenarioBank = config.scenario.make(SCENARIOS)
    everybody = candidates(config)
    seeds = sorted({seed for one in everybody for seed in one.seeds})
    measured: dict[str, JsonValue] = {}
    with recorded(name, config, runs, seeds=seeds, banks=[bank], measured=measured) if runs else nullcontext() as folder:
        done = match(bank, everybody, processes=processes, copies=copies, seed=config.seed)
        measured["largest_process_mb"] = done.largest_process_mb
        scores = pl.concat([done.scores, latency(bank, everybody, seed=config.seed)]) if timing else done.scores
        told, files = table(config, bank, scores), {"indicators": indicators(scores), "week": done.week}
        if asked := config.compare:
            files["comparison"] = summary(
                scores,
                reference=asked.reference,
                service_kwh=asked.budgets.service_kwh,
                plan=asked.plan,
                bounds=bounds(config, bank),
                unit=asked.unit,
            )
            told += "\n\n" + verdicts(files["comparison"], asked)
        if folder:
            write_whole(folder / "scores.parquet", scores.write_parquet)
            for file, rows in files.items():
                write_whole(folder / f"{file}.csv", rows.write_csv)
    typer.echo(told)
    if folder:
        typer.echo(f"\nSaved in {folder}")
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
        processes: Annotated[int, typer.Option(min=1, help="How many to play at once. The numbers do not change.")] = 1,
        copies: Annotated[int, typer.Option(min=1, help="Communities that go together in each one: less is less memory.")] = 64,
        timing: Annotated[bool, typer.Option("--timing", help="Measure also how long each control takes to decide.")] = False,
    ) -> None:
        """Compare the controls of a configuration. All of them play the same scenarios, and a table says what each one costs."""
        asked = load(config, Evaluation)
        play(asked, "evaluate", output or runs_folder(), processes=processes, copies=copies, timing=timing)
