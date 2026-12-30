"""``evaluate`` plays the controls and the bounds of a configuration with the same rows, layer and prices."""

import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from energypilot import provenance
from energypilot.commands.evaluate import Evaluation, evaluate, labels, table
from energypilot.config import ConfigError, load
from energypilot.contracts.scenario import ScenarioBank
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
    return config, bank, evaluate(config, bank)


def test_there_is_a_value_for_every_control_scenario_and_indicator(written: Path) -> None:
    config, _, scores = played(written)

    assert scores.columns == ["method", "seed", "scenario", "community", "block", "metric", "value"]
    assert scores.height == 3 * 3 * 3
    assert scores["method"].unique(maintain_order=True).to_list() == labels(config)
    assert labels(config) == ["idle", "self-consumption", "self-consumption (charge=flat-out)"]
    assert scores["metric"].unique(maintain_order=True).to_list() == ["cost", "service_kwh", "request_kwh"]
    assert scores["scenario"].n_unique() == 3
    assert scores["value"].is_finite().all()


def test_the_values_are_those_of_each_control_alone_by_home_and_week(written: Path) -> None:
    config, bank, _ = played(written)
    days = np.array([2, 1, 2])  # the second scenario ends before, and waits for the others
    bank = replace(bank, last_row=bank.first_row + 24 * days)
    rule = Choice(name="self-consumption", settings={"charge": "flat-out"}).make("energypilot.controllers")
    trace = run_episodes(BatchSimulator(bank, NoForecast(), 3), rule, Choice(name="boxes").make("energypilot.safety"))
    used = ServiceBudgets().costs(trace).sum(0).mean(1)

    scores = evaluate(config, bank).filter(pl.col("method").str.contains("flat-out"))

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


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param(CONFIG + "controller: { name: idle }", "controller: unknown key", id="unknown key"),
        pytest.param(CONFIG.replace("idle", "self-consumption"), "'self-consumption' is written twice", id="twice"),
        pytest.param(CONFIG.replace("controllers", "oracles").replace("idle", "x"), "oracles[0].name: ", id="bound"),
        pytest.param(CONFIG.partition("controllers")[0] + "safety: { name: boxes }", "there is nobody to play", id="nobody"),
        pytest.param(CONFIG.replace("persistence", "oracle"), "forecaster.name: energypilot.forecasting has no", id="forecast"),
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


def test_a_saved_run_holds_the_table_and_its_origin(written: Path, tmp_path: Path, run: Run) -> None:
    code, told, _ = run("evaluate", "--config", str(written), "--output", str(tmp_path / "mine"))

    assert code == 0
    (folder,) = (tmp_path / "mine").iterdir()
    assert str(folder) in told
    assert folder.name.split("-")[2] == "evaluate"
    assert sorted(file.name for file in folder.iterdir()) == ["config.json", "manifest.json", "scores.parquet", "status.json"]
    scores = pl.read_parquet(folder / "scores.parquet")
    assert scores.height == 27
    assert Evaluation.model_validate_json((folder / "config.json").read_text()) == load(written, Evaluation)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["seeds"] == [0]
    assert manifest["banks"][0]["split"] == "synthetic"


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
