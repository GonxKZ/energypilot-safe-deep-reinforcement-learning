"""``report``, as a person uses it: the documents of a folder, a real evaluation and its page."""

import json
import re
import shutil
from pathlib import Path

import polars as pl
import pytest

from energypilot.commands.report import Report, documents
from energypilot.reports.tables import differences
from tests.conftest import Run
from tests.reports.reader import read
from tests.reports.results import MAIN, write_results, write_run

ROOT = Path(__file__).parents[2]
DOCUMENT = "# Study\n\n<!-- table: study/main method cost -->\n<!-- /table -->\n"


@pytest.fixture
def study(tmp_path: Path) -> Path:
    write_results(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "study.md").write_text(DOCUMENT)
    return tmp_path


def test_the_tables_are_written_and_then_there_is_nothing_to_do(study: Path, run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(study)

    assert run("report", "tables") == (0, "docs/study.md: written\n", "")
    assert run("report", "tables") == (0, "Every table was up to date.\n", "")
    assert run("report", "check") == (0, "Every table says the same as its results. Documents read: 1\n", "")
    assert "| mpc | 46,13 |" in (study / "docs" / "study.md").read_text()


def test_the_check_ends_with_1_when_a_digit_is_different(study: Path, run: Run) -> None:
    run("report", "tables", "--output", str(study))
    write_results(study, text=MAIN.replace("46.128", "46.138"))

    code, told, errors = run("report", "check", "--output", str(study))

    assert (code, told) == (1, "")
    assert "docs/study.md:6: the table study/main says | mpc | 46,13 | and should say | mpc | 46,14 |" in errors
    assert errors.endswith("To put it right: energypilot report tables\n")


def test_the_file_of_settings_chooses_the_documents(study: Path, run: Run) -> None:
    (study / "notes.txt").write_text(DOCUMENT)
    settings = study / "report.yaml"
    settings.write_text("documents: [notes.*]")

    code, told, _ = run("report", "tables", "--config", str(settings), "--output", str(study))

    assert (code, told) == (0, f"{study / 'notes.txt'}: written\n")
    assert (study / "docs" / "study.md").read_text() == DOCUMENT


@pytest.mark.parametrize("command", ["tables", "check"])
def test_a_folder_without_documents_is_not_a_success(tmp_path: Path, run: Run, command: str) -> None:
    code, told, errors = run("report", command, "--output", str(tmp_path))

    assert (code, told) == (1, "")
    assert errors == f"error: {tmp_path}: there is no document called *.md or docs/**/*.md\n"


def test_an_error_in_a_document_leaves_the_others_as_they_were(study: Path, run: Run) -> None:
    (study / "docs" / "zeta.md").write_text("<!-- table: study/nothing -->\n<!-- /table -->\n")

    code, _, errors = run("report", "tables", "--output", str(study))

    assert code == 1
    assert errors == "error: docs/zeta.md:1: results/study/nothing.csv: there is no such file\n"
    assert (study / "docs" / "study.md").read_text() == DOCUMENT


def written(root: Path) -> list[Path]:
    """What `energypilot report check` reads there."""
    return documents(root, Report().documents)


def test_the_documents_of_this_repository_say_the_same_as_their_results() -> None:
    assert {ROOT / "README.md", ROOT / "docs" / "metricas.md"} <= set(written(ROOT))

    assert differences(ROOT, written(ROOT)) == []


def test_a_stale_table_in_any_of_them_would_be_told(tmp_path: Path) -> None:
    """The one before would also pass if nobody read the documents."""
    if (ROOT / "results").exists():
        shutil.copytree(ROOT / "results", tmp_path / "results")
    write_results(tmp_path)
    for document in written(ROOT):
        copy = tmp_path / document.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(f"{document.read_text()}\n{DOCUMENT}")

    told = differences(tmp_path, written(tmp_path))

    assert len(told) == len(written(ROOT))
    assert all("the table study/main says nothing and should say | Control | Coste |" in one for one in told)


CONFIG = """
title: Two days
scenario: { name: synthetic, settings: { scenarios: 2, days: 2 } }
forecaster: { name: persistence }
controllers: [{ name: idle }, { name: self-consumption }]
safety: { name: boxes }
compare: { reference: idle, budgets: { service_kwh: 0.5, request_kwh: 1.0 } }
"""


def test_an_evaluation_becomes_a_page(tmp_path: Path, run: Run) -> None:
    config = tmp_path / "match.yaml"
    config.write_text(CONFIG)
    run("evaluate", "--config", str(config), "--output", str(tmp_path / "runs"))
    (folder,) = (tmp_path / "runs").iterdir()

    code, told, _ = run("report", "html", str(folder))

    assert (code, told) == (0, f"Written in {folder / 'report.html'}\n")
    document = read((folder / "report.html").read_text())
    text = document.text()
    main = pl.read_csv(folder / "comparison.csv")
    saved = main.row(by_predicate=pl.col("method") == "self-consumption", named=True)["gain"]
    assert f"{saved:.2f}".replace(".", ",") in text
    assert json.loads((folder / "manifest.json").read_text())["commit"][:12] in text
    assert len(document.all("figure")) == 4


def test_several_runs_and_the_title_can_be_in_a_file(tmp_path: Path, run: Run) -> None:
    runs = [write_run(tmp_path / name, title=name) for name in ("warm", "cold")]
    settings = tmp_path / "page.yaml"
    settings.write_text(f"title: Two winters\nruns: {[str(one) for one in runs]}")

    code, told, _ = run("report", "html", "--config", str(settings), "--output", str(tmp_path / "page.html"))

    assert (code, told) == (0, f"Written in {tmp_path / 'page.html'}\n")
    document = read((tmp_path / "page.html").read_text())
    assert document.one("h1").text() == "Two winters"
    assert [one.text() for one in document.all("h2")] == ["Mapa de condiciones", "warm", "cold"]


def test_without_a_run_there_is_nothing_to_tell(run: Run) -> None:
    assert run("report", "html") == (2, "", "error: say which runs to tell, after the command or in the file of --config\n")


def test_a_folder_that_is_not_a_run_is_told(tmp_path: Path, run: Run) -> None:
    code, _, errors = run("report", "html", str(tmp_path))

    assert code == 1
    assert errors == f"error: {tmp_path}/status.json: there is no such file, so {tmp_path} is not a finished run of evaluate\n"


@pytest.mark.parametrize("file", ["comparison.csv", "manifest.json", "status.json"])
def test_a_file_that_cannot_be_read_is_told_by_its_name(tmp_path: Path, run: Run, file: str) -> None:
    folder = write_run(tmp_path / "run")
    (folder / file).write_bytes(b"")

    code, told, errors = run("report", "html", str(folder))

    assert (code, told) == (1, "")
    assert errors.startswith(f"error: {folder / file}: ")


@pytest.mark.parametrize(("command", "place"), [("tables", "Folder"), ("check", "Folder"), ("html", "File to write")])
def test_every_report_takes_a_configuration_and_a_place(run: Run, command: str, place: str) -> None:
    code, told, _ = run("report", command, "--help")

    assert code == 0
    assert re.search(r"--config \S+ +File with the title", told)
    assert re.search(rf"--output \S+ +{place}", told)
