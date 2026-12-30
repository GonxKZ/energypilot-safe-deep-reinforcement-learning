"""The tables of the documents come from the files of results, and a copy that has gone stale is told."""

import json
import re
from pathlib import Path

import pytest

from energypilot.reports import ReportError
from energypilot.reports._words import MINUS
from energypilot.reports.tables import differences, refresh
from tests.reports.results import MAIN, write_results

DOCUMENT = """\
# Study

What it costs, by home and week:

<!-- table: study/main method cost gain interval verdict -->
<!-- /table -->

The rest of the text stays as it was: 46,13.
"""
WRITTEN = f"""\
<!-- table: study/main method cost gain interval verdict -->
| Control | Coste | Ahorro | Intervalo del 95 % | Veredicto |
| --- | ---: | ---: | ---: | --- |
| mpc | 46,13 | 3,75 | [1,50; 6,00] | gana |
| self-consumption | 49,90 | 0,00 | [0,00; 0,00] | referencia |
| idle \\| nobody | 69,72 | {MINUS}19,82 | [{MINUS}22,50; {MINUS}17,10] | pierde |
<!-- /table -->
"""


@pytest.fixture
def study(tmp_path: Path) -> Path:
    """A repository with a document and its results."""
    write_results(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "study.md").write_text(DOCUMENT)
    return tmp_path


def document(study: Path) -> Path:
    return study / "docs" / "study.md"


def test_the_table_is_written_between_its_marks_and_nothing_else_changes(study: Path) -> None:
    assert refresh(study, [document(study)]) == [document(study)]

    text = document(study).read_text()
    assert WRITTEN in text
    assert text.replace(WRITTEN, "").splitlines() == [line for line in DOCUMENT.splitlines() if not line.startswith("<!--")]


def test_a_second_time_there_is_nothing_to_write(study: Path) -> None:
    refresh(study, [document(study)])
    before = document(study).stat().st_mtime_ns

    assert refresh(study, [document(study)]) == []
    assert document(study).stat().st_mtime_ns == before


def test_without_a_choice_the_table_has_every_column_of_the_file(study: Path) -> None:
    document(study).write_text("<!-- table: study/main -->\n<!-- /table -->\n")

    refresh(study, [document(study)])

    _, header, _, first, *_, last, _ = document(study).read_text().splitlines()
    assert header == "| Control | Coste | Ahorro | Desde | Hasta | Cumple | Veredicto | Autoconsumo | batches |"
    # What nobody has given a format to is written as in the file, with its zeros.
    assert first == "| mpc | 46,13 | 3,75 | 1,50 | 6,00 | sí | gana | 81,2 % | 1,50 |"
    assert last == f"| idle \\| nobody | 69,72 | {MINUS}19,82 | {MINUS}22,50 | {MINUS}17,10 | no | pierde | — | {MINUS}3 |"


def test_a_document_that_says_the_same_as_its_results_has_no_differences(study: Path) -> None:
    refresh(study, [document(study)])

    assert differences(study, [document(study)]) == []


@pytest.mark.parametrize("stale", ["document", "results"])
def test_one_digit_is_enough_to_be_told(study: Path, stale: str) -> None:
    refresh(study, [document(study)])
    if stale == "document":
        document(study).write_text(document(study).read_text().replace("46,13 |", "46,18 |"))
    else:
        write_results(study, text=MAIN.replace("46.128", "46.178"))

    (told,) = differences(study, [document(study)])

    assert told.startswith("docs/study.md:8: the table study/main ")
    says, should = ("46,18", "46,13") if stale == "document" else ("46,13", "46,18")
    assert f"says | mpc | {says} |" in told
    assert f"should say | mpc | {should} |" in told


def test_a_row_too_many_is_told_too(study: Path) -> None:
    refresh(study, [document(study)])
    extra = "| other | 1,00 | 2,00 | [3,00; 4,00] | gana |\n<!-- /table -->"
    document(study).write_text(document(study).read_text().replace("<!-- /table -->", extra))

    (told,) = differences(study, [document(study)])

    assert "docs/study.md:11" in told
    assert "| other |" in told


def test_an_example_in_a_block_of_code_is_not_a_table(study: Path) -> None:
    example = "```html\n<!-- table: name -->\n<!-- /table -->\n```\n"
    document(study).write_text(example)

    assert refresh(study, [document(study)]) == []
    assert differences(study, [document(study)]) == []


@pytest.mark.parametrize(
    ("mark", "message"),
    [
        pytest.param("study/other", "results/study/other.csv: there is no such file", id="no file"),
        pytest.param(
            "study/main method price", "results/study/main.csv has no column price; it has method, cost, gain", id="column"
        ),
        pytest.param("../secret", "'../secret' is not the name of a file inside results", id="outside"),
        pytest.param("/etc/passwd", "'/etc/passwd' is not the name of a file inside results", id="absolute"),
    ],
)
def test_a_table_that_cannot_be_made_is_an_error_with_its_line(study: Path, mark: str, message: str) -> None:
    (study / "secret.csv").write_text(MAIN)
    document(study).write_text(f"text\n\n<!-- table: {mark} -->\n<!-- /table -->\n")

    for act in (refresh, differences):
        with pytest.raises(ReportError) as error:
            act(study, [document(study)])
        assert str(error.value).startswith("docs/study.md:3: ")
        assert message in str(error.value)


@pytest.mark.parametrize("text", ["<!-- table: study/main -->\n", "<!-- table: study/main -->\n" * 2 + "<!-- /table -->\n"])
def test_a_table_without_an_end_is_an_error_and_does_not_eat_the_document(study: Path, text: str) -> None:
    document(study).write_text(text)

    with pytest.raises(ReportError, match=r"docs/study\.md:1: the table study/main has no end: write <!-- /table --> after it"):
        refresh(study, [document(study)])

    assert document(study).read_text() == text


@pytest.mark.parametrize(
    "line", ["<!-- table study/main -->", "  <!--table: study/main-->", "<!-- Table: study/main -->", "<!-- /table -->"]
)
def test_a_mark_that_is_badly_written_is_an_error_and_not_a_table_that_nobody_checks(study: Path, line: str) -> None:
    document(study).write_text(f"text\n{line}\n")

    with pytest.raises(ReportError, match=r"docs/study\.md:2: a table begins with <!-- table: folder/name --> and ends with"):
        differences(study, [document(study)])


@pytest.mark.parametrize("clean", [False, None])
def test_what_comes_from_changes_without_a_commit_is_not_published(study: Path, clean: bool | None) -> None:
    write_results(study, clean=clean)

    with pytest.raises(ReportError, match=r"results/study/manifest\.json does not come from a clean commit"):
        refresh(study, [document(study)])


def test_what_nobody_knows_where_it_comes_from_is_not_published(study: Path) -> None:
    (study / "results" / "study" / "manifest.json").unlink()

    with pytest.raises(ReportError, match=r"results/study/manifest\.json: there is no such file"):
        refresh(study, [document(study)])


@pytest.mark.parametrize(
    ("file", "content"),
    [
        pytest.param("main.csv", b"", id="empty"),
        pytest.param("main.csv", b"<<<<<<< HEAD\nmethod,cost\n", id="the marks of a conflict"),
        pytest.param("main.csv", "method,coût\n".encode("latin-1"), id="not in UTF-8"),
        pytest.param("manifest.json", b'{"clean": tr', id="cut in half"),
    ],
)
def test_results_that_cannot_be_read_are_told_by_their_name(study: Path, file: str, content: bytes) -> None:
    (study / "results" / "study" / file).write_bytes(content)

    with pytest.raises(ReportError, match=rf"^docs/study\.md:5: results/study/{re.escape(file)}: "):
        refresh(study, [document(study)])


def test_nor_is_a_document_that_is_not_text(study: Path) -> None:
    document(study).write_bytes(b"\xff\xfe")

    with pytest.raises(ReportError, match=r"^docs/study\.md: "):
        differences(study, [document(study)])


def test_nor_is_a_run_that_did_not_finish(study: Path) -> None:
    (study / "results" / "study" / "status.json").write_text(json.dumps({"status": "failed", "reason": "OSError: full"}))

    with pytest.raises(ReportError, match=r"results/study/status\.json says that the run did not finish"):
        refresh(study, [document(study)])
