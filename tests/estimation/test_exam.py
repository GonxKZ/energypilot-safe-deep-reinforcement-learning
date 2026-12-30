"""How the answers are marked, and an exam short enough to sit in a test."""

import json
import subprocess
import sys
from math import nan
from pathlib import Path

import polars as pl
import pytest
import torch

from energypilot.estimation._exam import ExamSettings, examine, marks
from energypilot.estimation._problem import POLICIES
from energypilot.estimation._reading import EvidenceSettings, NetworkSettings, RegressionSettings

FITS = {"fitted-q", "fitted-q-few", "fitted-q-regression", "fitted-q-regression-few", "fitted-q-by-hand"}
METHODS = FITS | {
    "replay",
    "replay-wrong-battery",
    "no-change",
    "importance",
    "importance-plain",
    "doubly-robust",
    "doubly-robust-plain",
}


def answers(*rows: tuple[int, str, float, float, bool]) -> pl.DataFrame:
    """Repetition, policy, value, half width of the interval and whether the method stands by it."""
    columns = ["repetition", "policy", "value", "half", "reliable"]
    return pl.DataFrame(rows, schema=columns, orient="row").with_columns(
        quantity=pl.lit("reward"),
        method=pl.lit("some"),
        low=pl.col("value") - pl.col("half"),
        high=pl.col("value") + pl.col("half"),
    )


TRUTH = pl.DataFrame({"policy": ["rule", "good", "bad"], "reward": [-1.0, -0.8, -2.0], "over_kwh": [3.0, 1.0, 5.0]})
WELL = [(0, "rule", -1.0, 0.1, True), (0, "good", -0.92, 0.2, True), (0, "bad", -1.4, 0.1, False)]
BADLY = [(1, "rule", -1.0, 0.1, True), (1, "good", -1.6, 0.1, True), (1, "bad", -0.8, 0.1, False)]


def test_the_marks_are_error_order_and_what_choosing_with_it_costs() -> None:
    (mark,) = marks(answers(*WELL, *BADLY), TRUTH).to_dicts()

    # Between the best and the worst there is 1.2. The first time it is wrong by 0, 0.1 and 0.5 of that and chooses well. The
    # second one, by 0, 0.67 and 1, with the order the other way round, and it chooses the worst.
    assert (mark["quantity"], mark["method"], mark["repetitions"]) == ("reward", "some", 2)
    assert mark["error"] == pytest.approx((0.2 + 5 / 9) / 2)
    assert mark["error_95"] == pytest.approx(2 / 3 + 0.75 / 3)
    assert mark["order"] == pytest.approx(0.0)
    assert mark["regret"] == pytest.approx(0.5)
    assert mark["covered"] == pytest.approx(3 / 6)
    assert mark["refused"] == pytest.approx(2 / 6)
    # Whoever heeds the verdict chooses well the first time and keeps the rule the second one.
    assert mark["regret_heeding"] == pytest.approx((0.2 / 1.2) / 2)


def test_of_what_is_spent_the_least_is_the_best() -> None:
    spent = answers((0, "rule", 3.0, 0.1, True), (0, "good", 1.0, 0.1, True), (0, "bad", 0.5, 0.1, True))

    (mark,) = marks(spent.with_columns(quantity=pl.lit("over_kwh")), TRUTH).to_dicts()

    assert mark["regret"] == pytest.approx(1.0)
    assert mark["error"] == pytest.approx(4.5 / 4 / 3)


def test_who_says_the_same_of_everybody_has_no_order_and_keeps_the_rule() -> None:
    (mark,) = marks(answers(*[(0, policy, -1.1, 0.1, True) for policy in ("bad", "good", "rule")]), TRUTH).to_dicts()

    assert mark["order"] is None
    assert mark["regret"] == mark["regret_heeding"] == pytest.approx(0.2 / 1.2)


def test_who_has_no_value_is_not_right_and_nobody_chooses_it() -> None:
    without = answers((0, "rule", -1.1, 0.1, True), (0, "good", nan, nan, False), (0, "bad", -2.0, 0.1, True))

    (mark,) = marks(without, TRUTH).to_dicts()

    assert mark["missing"] == pytest.approx(1 / 3)
    assert mark["error"] == pytest.approx((0.1 / 1.2 + 0) / 2)
    assert mark["regret"] == pytest.approx(0.2 / 1.2)


@pytest.fixture(scope="module")
def sat(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("exam")
    settings = ExamSettings(
        tries=0.5,
        weeks=4,
        repetitions=2,
        truth_windows=2100,
        evidence=EvidenceSettings(fits=2, fit=NetworkSettings(steps=60, width=8, batch=32)),
        regression=RegressionSettings(functions=30),
    )
    examine(settings, folder)
    return folder


def test_the_exam_asks_every_method_about_every_policy(sat: Path) -> None:
    answered = pl.read_csv(sat / "answers.csv")

    assert set(answered["method"]) == METHODS
    assert set(answered["policy"]) == set(POLICIES)
    assert len(answered) == 2 * 2 * len(METHODS) * len(POLICIES)  # repetitions and quantities
    assert not answered.filter(pl.col("method").is_in(FITS))["value"].is_nan().any()
    assert set(pl.read_csv(sat / "signals.csv")["method"]) == FITS


def test_the_marks_can_be_computed_again_from_the_answers(sat: Path) -> None:
    again = marks(pl.read_csv(sat / "answers.csv"), pl.read_csv(sat / "truth.csv"))

    written = pl.read_csv(sat / "marks.csv")

    assert written.columns == again.columns
    for name in ("error", "order", "regret", "covered", "refused"):
        assert written[name].to_list() == pytest.approx(again[name].to_list(), abs=1e-4)


def test_repeating_the_series_is_almost_the_truth(sat: Path) -> None:
    error = dict(pl.read_csv(sat / "marks.csv").filter(pl.col("quantity") == "reward").select("method", "error").iter_rows())

    assert error["replay"] < 0.05
    assert error["replay"] < error["replay-wrong-battery"]
    assert error["replay"] < error["importance-plain"]


def test_every_answer_is_about_its_own_policy(sat: Path) -> None:
    """Half of the record is at random, so even four weeks tell apart who charges in the dear hours."""
    said = pl.read_csv(sat / "answers.csv").filter(pl.col("quantity") == "reward")

    for method in ("fitted-q-by-hand", "fitted-q-regression-few"):
        value = dict(said.filter(pl.col("method") == method).group_by("policy").agg(pl.col("value").mean()).iter_rows())
        assert value["backwards"] < value["idle"] < value["rule"]


def test_the_truth_is_that_of_the_first_study(sat: Path) -> None:
    """2,100 days are enough to tell it is the same problem: the report gives -1.509, -2.96 and -4.753."""
    truth = dict(pl.read_csv(sat / "truth.csv").select("policy", "reward").iter_rows())

    assert [truth[name] for name in ("rule", "idle", "backwards")] == pytest.approx([-1.509, -2.96, -4.753], abs=0.1)


def test_the_exam_says_where_its_numbers_come_from(sat: Path) -> None:
    manifest = json.loads((sat / "manifest.json").read_text())

    assert manifest["settings"]["repetitions"] == 2
    assert {"command", "commit", "clean", "versions", "duration_s", "frequency_ghz"} <= set(manifest)


@pytest.mark.skipif(torch.cuda.is_available(), reason="this machine has the card")
def test_without_the_card_it_fails_before_starting(tmp_path: Path) -> None:
    with pytest.raises((AssertionError, RuntimeError), match="CUDA|NVIDIA"):
        examine(ExamSettings(), tmp_path / "exam", where="cuda")

    assert not (tmp_path / "exam").exists()


@pytest.mark.parametrize("option", [("--days", "0"), ("--tries", "2"), ("--device", "tpu")])
def test_a_wrong_option_is_told_without_starting(option: tuple[str, str]) -> None:
    command = [sys.executable, "-m", "energypilot.estimation", "nowhere", *option]

    done = subprocess.run(command, capture_output=True, text=True, check=False)

    assert done.returncode == 2
    assert "Invalid value" in done.stderr


def test_the_same_exam_gives_the_same_answers(sat: Path, tmp_path: Path) -> None:
    examine(ExamSettings.from_raw(json.loads((sat / "manifest.json").read_text())["settings"]), tmp_path)

    for file in ("answers.csv", "signals.csv", "truth.csv", "marks.csv"):
        assert (tmp_path / file).read_text() == (sat / file).read_text()
