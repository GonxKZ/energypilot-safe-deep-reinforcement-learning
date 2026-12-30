"""``evaluate`` plays the controls and the bounds of a configuration with the same rows, layer and prices."""

import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from energypilot import provenance
from energypilot.commands.evaluate import Evaluation, candidates, table
from energypilot.config import ConfigError, load
from energypilot.contracts.scenario import ScenarioBank
from energypilot.evaluation.candidate import Candidate
from energypilot.evaluation.match import evaluate
from energypilot.outcomes.bill import bill
from energypilot.outcomes.budgets import ServiceBudgets
from energypilot.registry import Choice
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes
from tests.conftest import Offer, Run
from tests.contracts.doubles import NoForecast

CONFIG = """
scenario: { name: synthetic, settings: { scenarios: 3, days: 2, home_import_kw: 4 } }
forecaster: { name: persistence }
controllers: [{ name: idle }, { name: self-consumption }, { name: self-consumption, settings: { charge: flat-out } }]
safety: { name: boxes }
"""
REPLAY = """
from energypilot.registry import Component, Settings
from tests.contracts.doubles import Replay

COMPONENT = Component("replay", Settings, lambda _: Replay())
"""


@pytest.fixture
def written(tmp_path: Path) -> Path:
    path = tmp_path / "match.yaml"
    path.write_text(CONFIG)
    return path


def played(path: Path) -> tuple[Evaluation, ScenarioBank, pl.DataFrame]:
    config = load(path, Evaluation)
    bank: ScenarioBank = config.scenario.make("energypilot.scenarios")
    return config, bank, evaluate(bank, candidates(config), seed=config.seed)


def names(config: Evaluation) -> list[str]:
    return [one.method for one in candidates(config)]


def test_there_is_a_value_for_every_control_scenario_and_indicator(written: Path) -> None:
    config, _, scores = played(written)

    metrics = scores["metric"].unique()
    assert {"cost", "service_kwh", "request_kwh", "battery_life", "community_peak_kw", "co2_kg", "alarms"} <= set(metrics)
    assert scores.height == 3 * 3 * len(metrics)
    assert scores["method"].unique(maintain_order=True).to_list() == names(config)
    assert names(config) == ["idle", "self-consumption", "self-consumption (charge=flat-out)"]
    assert scores["scenario"].n_unique() == 3


def test_the_values_are_those_of_each_control_alone_by_home_and_week(written: Path) -> None:
    config, bank, _ = played(written)
    everybody = candidates(config)
    days = np.array([2, 1, 2])  # the second scenario ends before, and waits for the others
    bank = replace(bank, last_row=bank.first_row + 24 * days)
    rule = Choice(name="self-consumption", settings={"charge": "flat-out"}).make("energypilot.controllers")
    trace = run_episodes(BatchSimulator(bank, NoForecast(), 3), rule, Choice(name="boxes").make("energypilot.safety"))
    used = ServiceBudgets().costs(trace).sum(0).mean(1)

    scores = evaluate(bank, everybody).filter(pl.col("method").str.contains("flat-out"))

    def told(metric: str) -> list[float]:
        return scores.filter(metric=metric)["value"].to_list()

    assert told("cost") == pytest.approx((bill(trace, bank).mean(1) * 7 / days).tolist())
    assert told("service_kwh") == pytest.approx((used[:, 0] * 7 / days).tolist())
    assert told("request_kwh") == pytest.approx((used[:, 1] * 7 / days).tolist())
    assert max(told("request_kwh")) > 0


def test_the_seed_of_the_configuration_reaches_the_control_and_the_table(written: Path, offer: Offer) -> None:
    offer(
        "controllers",
        "dice.py",
        """
from energypilot.controllers.idle import Idle
from energypilot.registry import Component, Settings

SEEDS = []

class Dice(Idle):
    name = "dice"

    def reset(self, copies, seed):
        SEEDS.append(seed)

COMPONENT = Component("dice", Settings, lambda _: Dice())
""",
    )
    written.write_text(CONFIG.replace("name: idle", "name: dice") + "seed: 7")

    _, _, scores = played(written)

    assert import_module("energypilot.controllers.dice").SEEDS == [7]
    assert scores["seed"].unique().to_list() == [7]


def test_a_setting_with_several_values_goes_from_the_file_to_the_table(written: Path, offer: Offer) -> None:
    offer(
        "controllers",
        "stepped.py",
        """
from energypilot.controllers.idle import Idle
from energypilot.registry import Component, Settings

class Steps(Settings):
    steps_kw: tuple[float, ...] = ()

COMPONENT = Component("stepped", Steps, lambda _: Idle())
""",
    )
    written.write_text(CONFIG.replace("name: idle", "name: stepped, settings: { steps_kw: [1, 2.5] }"))

    _, _, scores = played(written)

    assert scores["method"][0] == "stepped (steps_kw=[1.0, 2.5])"


def test_a_bound_plays_the_plan_of_its_oracle(written: Path, offer: Offer) -> None:
    offer("oracles", "replay.py", REPLAY)
    written.write_text(CONFIG + "oracles: [{ name: replay }]")

    config, bank, scores = played(written)

    cost = scores.filter(metric="cost").group_by("method").agg(pl.col("value").mean())
    paid = dict(cost.iter_rows())
    assert paid["replay"] == pytest.approx(paid["self-consumption"], rel=0.02)  # the rule that the plan repeats
    assert paid["replay"] != pytest.approx(paid["idle"], rel=0.02)
    lines = {line.split()[0]: line for line in table(config, bank, scores).splitlines() if line}
    assert "*" in lines["replay"]
    assert "*" not in lines["idle"]


def test_the_fallback_is_given_to_the_layer_that_asks_for_it(written: Path, offer: Offer) -> None:
    offer(
        "safety",
        "timid.py",
        """
from dataclasses import replace
from energypilot.registry import Component, Settings
from energypilot.safety.boxes import Boxes

class Timid(Boxes):
    needs_fallback = True

    def rule(self, case):
        return super().rule(replace(case, requested_kw=case.fallback_kw))

COMPONENT = Component("timid", Settings, lambda _: Timid())
""",
    )
    written.write_text(CONFIG.replace("boxes", "timid"))
    with pytest.raises(ConfigError, match="the safety layer 'timid' needs a control in fallback"):
        load(written, Evaluation)

    written.write_text(CONFIG.replace("boxes", "timid") + "fallback: { name: idle }")
    _, _, scores = played(written)

    cost = scores.filter(metric="cost").pivot("method", index="scenario", values="value").drop("scenario").to_numpy()
    np.testing.assert_allclose(cost[:, 1:], cost[:, :1].repeat(2, axis=1))


def test_what_a_rival_says_about_itself_goes_before_what_the_file_says_for_all(written: Path) -> None:
    written.write_text("""
scenario: { name: synthetic }
forecaster: { name: persistence }
controllers:
  - { name: idle }
  - name: self-consumption
    method: with a crystal ball
    settings: { charge: flat-out }
    forecaster: { name: perfect }
    fallback: { name: idle }
    seeds: [3, 8]
safety: { name: boxes }
seed: 5
""")

    first, second = candidates(load(written, Evaluation))

    assert first == Candidate(
        method="idle",
        control=Choice(name="idle"),
        forecaster=Choice(name="persistence"),
        safety=Choice(name="boxes"),
        seeds=(5,),
    )
    assert second == Candidate(
        method="with a crystal ball",
        control=Choice(name="self-consumption", settings={"charge": "flat-out"}),
        forecaster=Choice(name="perfect"),
        safety=Choice(name="boxes"),
        fallback=Choice(name="idle"),
        seeds=(3, 8),
    )


def test_only_the_rival_that_knows_the_future_has_a_star(written: Path) -> None:
    written.write_text(CONFIG.replace("name: idle", "name: idle, forecaster: { name: perfect }"))

    lines = [line for line in table(*played(written)).splitlines() if line.startswith(("idle", "self-consumption"))]

    assert ["*" in line for line in lines] == [True, False, False]


BUDGETS = "budgets: { service_kwh: 0.5, request_kwh: 1.0 }"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param(CONFIG + "controller: { name: idle }", "controller: unknown key", id="unknown key"),
        pytest.param(CONFIG.replace("idle", "self-consumption"), "'self-consumption' is written twice", id="twice"),
        pytest.param(CONFIG.replace("controllers", "oracles").replace("idle", "x"), "oracles[0].name: ", id="bound"),
        pytest.param(CONFIG.partition("controllers")[0] + "safety: { name: boxes }", "there is nobody to play", id="nobody"),
        pytest.param(CONFIG.replace("persistence", "oracle"), "forecaster.name: energypilot.forecasting has no", id="forecast"),
        pytest.param(CONFIG.replace("idle", "idle, method: self-consumption"), "'self-consumption' is written twice", id="names"),
        pytest.param(
            CONFIG.replace("idle", "idle, seeds: [1, 2, 1]"), "controllers[0].seeds: a seed is written twice", id="seeds"
        ),
        pytest.param(CONFIG.replace("idle", 'idle, method: "a\\nb"'), "controllers[0].method: String should match", id="lines"),
        pytest.param(
            CONFIG.replace("idle", "idle, safety: { name: x }"), "controllers[0].safety.name: energypilot.safety", id="layer"
        ),
        pytest.param(
            CONFIG + f"compare: {{ reference: idler, {BUDGETS} }}",
            "compare.reference: nobody is called 'idler'; there are idle, self-consumption, self-consumption (charge=flat-out)",
            id="reference",
        ),
        pytest.param(
            CONFIG + f"compare: {{ reference: idle, plan: best, {BUDGETS} }}", "compare.plan: nobody is called 'best'", id="plan"
        ),
        pytest.param(CONFIG + "compare: { reference: idle }", "compare.budgets: Field required", id="budgets"),
        pytest.param(
            CONFIG + "compare: { reference: idle, budgets: not/there.yaml }",
            "not/there.yaml: No such file or directory",
            id="file",
        ),
    ],
)
def test_a_configuration_that_makes_no_sense_is_refused(written: Path, text: str, message: str) -> None:
    written.write_text(text)

    with pytest.raises(ConfigError) as error:
        load(written, Evaluation)

    assert message in str(error.value)


def test_the_table_has_one_line_for_each_control(written: Path) -> None:
    config, bank, scores = played(written)

    told = table(config, bank, scores)

    lines = [line for line in told.splitlines() if line.startswith(("idle", "self-consumption"))]
    assert len(lines) == 3
    mean = scores.filter(method="idle", metric="cost")["value"].mean()
    assert f"{mean:.2f}" in lines[0]
    assert "3 scenarios of 2 days, 4 homes each" in told
    assert "knows the future" not in told


def test_a_forecast_that_knows_the_future_is_told(written: Path) -> None:
    written.write_text(CONFIG.replace("persistence", "perfect"))
    config, bank, scores = played(written)

    assert "perfect, which knows the future" in table(config, bank, scores)


def saved(folder: Path) -> Path:
    (run,) = folder.iterdir()
    return run


def test_a_saved_run_holds_the_tables_and_their_origin(written: Path, tmp_path: Path, run: Run) -> None:
    code, told, _ = run("evaluate", "--config", str(written), "--output", str(tmp_path / "mine"))

    assert code == 0
    folder = saved(tmp_path / "mine")
    assert str(folder) in told
    assert folder.name.split("-")[2] == "evaluate"
    files = ["config.json", "indicators.csv", "manifest.json", "scores.parquet", "status.json", "week.csv"]
    assert sorted(file.name for file in folder.iterdir()) == files
    scores, wide = pl.read_parquet(folder / "scores.parquet"), pl.read_csv(folder / "indicators.csv")
    assert wide.height == 9
    assert wide["cost"].to_list() == scores.filter(metric="cost")["value"].to_list()
    assert wide.columns[5:] == scores["metric"].unique(maintain_order=True).to_list()
    week = pl.read_csv(folder / "week.csv")
    assert week.group_by("method", maintain_order=True).len().rows() == [
        (name, 48) for name in wide["method"].unique(maintain_order=True)
    ]
    assert Evaluation.model_validate_json((folder / "config.json").read_text()) == load(written, Evaluation)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["seeds"] == [0]
    assert manifest["banks"][0]["split"] == "synthetic"


COMPARED = CONFIG.replace("name: idle", "name: idle, seeds: [4, 2]") + "compare: { reference: self-consumption, budgets: LIMITS }"


def test_with_a_reference_it_tells_who_complies_what_it_saves_and_how_sure_that_is(
    written: Path, tmp_path: Path, run: Run
) -> None:
    limits = tmp_path / "budgets.yaml"
    limits.write_text("{ service_kwh: 0.5, request_kwh: 1.0 }")
    written.write_text(COMPARED.replace("LIMITS", str(limits)))

    code, told, _ = run("evaluate", "--config", str(written), "--output", str(tmp_path / "mine"))

    assert code == 0
    folder = saved(tmp_path / "mine")
    main = pl.read_csv(folder / "comparison.csv")
    assert sorted(main["method"]) == ["idle", "self-consumption", "self-consumption (charge=flat-out)"]
    idle = main.row(by_predicate=pl.col("method") == "idle", named=True)
    costs = pl.read_csv(folder / "indicators.csv").group_by("method").agg(pl.col("cost").mean())
    paid = dict(costs.iter_rows())
    assert idle["gain"] == pytest.approx(paid["self-consumption"] - paid["idle"])
    assert (idle["seeds"], idle["verdict"]) == (2, "loses")
    (line,) = [line for line in told.partition("What each one saves")[2].splitlines() if line.startswith("idle")]
    assert line.split() == ["idle", *(f"{idle[key]:.2f}" for key in ("gain", "low", "high")), "0", "of", "2", "loses"]
    assert "misses 0.5 kWh of service at most" in told
    assert "There are few stretches of time" in told
    config = json.loads((folder / "config.json").read_text())
    assert config["compare"]["budgets"] == {"service_kwh": 0.5, "request_kwh": 1.0}  # the numbers, and not where they were
    assert json.loads((folder / "manifest.json").read_text())["seeds"] == [0, 2, 4]


def test_the_plan_gives_a_scale_to_what_is_saved(written: Path, tmp_path: Path, run: Run, offer: Offer) -> None:
    offer("oracles", "replay.py", REPLAY)
    written.write_text(CONFIG + f"oracles: [{{ name: replay }}]\ncompare: {{ reference: idle, plan: replay, {BUDGETS} }}")

    _, told, _ = run("evaluate", "--config", str(written), "--output", str(tmp_path / "mine"))

    places = {
        line[:36].strip(): line.split("%")[0].split()[-1] for line in told.splitlines() if line.endswith(("wins", "reference"))
    }
    assert places["replay *"] == "100"
    assert places["idle"] == "0"
    main = pl.read_csv(saved(tmp_path / "mine") / "comparison.csv")
    assert main.filter("bound")["method"].to_list() == ["replay"]


def test_the_groups_the_processes_and_the_times_do_not_change_the_files(written: Path, tmp_path: Path, run: Run) -> None:
    words = ["evaluate", "--config", str(written), "--output"]
    run(*words, str(tmp_path / "alone"))

    code, _, errors = run(*words, str(tmp_path / "shared"), "--processes", "2", "--copies", "1", "--timing")

    assert code == 0, errors
    alone, shared = saved(tmp_path / "alone"), saved(tmp_path / "shared")
    assert (alone / "week.csv").read_bytes() == (shared / "week.csv").read_bytes()
    timed = pl.read_csv(shared / "indicators.csv")
    assert timed["decision_ms"].is_not_null().sum() == 3  # once for each control, in the first scenario
    assert timed.drop("decision_ms", "decision_ms_p95").equals(pl.read_csv(alone / "indicators.csv"))
    for folder in (alone, shared):
        assert json.loads((folder / "manifest.json").read_text())["largest_process_mb"] > 50


@pytest.mark.parametrize("clean", [True, False, None])
def test_the_warning_about_the_code_says_the_same_as_the_manifest(
    written: Path, tmp_path: Path, run: Run, monkeypatch: pytest.MonkeyPatch, clean: bool | None
) -> None:
    """The folder of the run can be a change by itself, if it is in the repository and git does not ignore it."""
    answers = iter([clean])
    monkeypatch.setattr(provenance, "source", lambda: {"commit": "0123abc", "clean": next(answers, False)})

    _, told, _ = run("evaluate", "--config", str(written), "--output", str(tmp_path / "mine"))

    (folder,) = (tmp_path / "mine").iterdir()
    assert json.loads((folder / "manifest.json").read_text())["clean"] is clean
    assert ("cannot be published" in told) == (clean is False)
