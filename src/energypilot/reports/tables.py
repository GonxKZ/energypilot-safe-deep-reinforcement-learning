"""The tables of the documents, each between two marks and made from a file of results. Nobody copies a number by hand.

``<!-- table: references/main -->`` asks for ``results/references/main.csv`` whole, and names after it choose columns.
``<!-- /table -->`` ends it. Next to the file there has to be the ``manifest.json`` of the run that made it.
"""

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path, PurePosixPath
from typing import Any

import polars as pl

from energypilot.reports import ReportError
from energypilot.reports._words import NOTHING, column, is_number, told
from energypilot.runs import write_whole

MARK = re.compile(r"<!-- table: (\S+)((?: \S+)*) -->")
END = "<!-- /table -->"
LIKE_A_MARK = re.compile(r"<!--\s*/?table\b", re.IGNORECASE)
RESULTS = "results"


def refresh(root: Path, documents: Sequence[Path]) -> list[Path]:
    """Write again the tables whose results have changed, and tell which documents were not up to date."""
    stale: dict[Path, str] = {}
    for document in documents:
        text = _text(document)
        lines, end = text.splitlines(keepends=True), 0
        fresh: list[str] = []
        for table in _tables(root, document, text):
            fresh += [*lines[end : table.first], *(f"{line}\n" for line in table.should)]
            end = table.first + len(table.says)
        new = "".join([*fresh, *lines[end:]])
        if new != text:
            stale[document] = new
    # Only now, so that an error in one of them does not leave the others half done.
    for document, new in stale.items():
        write_whole(document, lambda draft, new=new: draft.write_text(new, encoding="utf-8"))
    return list(stale)


def differences(root: Path, documents: Sequence[Path]) -> list[str]:
    """The first line of each table that does not say what its results say."""
    found: list[str] = []
    for document in documents:
        for table in _tables(root, document, _text(document)):
            for i, (says, should) in enumerate(zip_longest(table.says, table.should)):
                if says != should:
                    where = f"{_place(root, document)}:{table.first + i + 1}"
                    found.append(f"{where}: the table {table.name} says {says or 'nothing'} and should say {should or 'nothing'}")
                    break
    return found


@dataclass(frozen=True, slots=True)
class _Table:
    name: str
    first: int  # line after the mark, from 0
    says: list[str]
    should: list[str]


def _tables(root: Path, document: Path, text: str) -> Iterator[_Table]:
    """Every table of a document. A mark that cannot be read is an error, because nobody would check its table."""
    lines, end = text.splitlines(), -1
    for i, line in _outside_code(lines):
        if i <= end or not LIKE_A_MARK.match(line):
            continue
        where, mark = f"{_place(root, document)}:{i + 1}", MARK.fullmatch(line)
        if mark is None:
            raise ReportError(f"{where}: a table begins with <!-- table: folder/name --> and ends with {END}")
        name = mark[1]
        end = next((j for j in range(i + 1, len(lines)) if LIKE_A_MARK.match(lines[j].strip())), len(lines))
        if [line.strip() for line in lines[end : end + 1]] != [END]:
            raise ReportError(f"{where}: the table {name} has no end: write {END} after it")
        try:
            should = _written(root, name, mark[2].split())
        except ReportError as error:
            raise ReportError(f"{where}: {error}") from error
        yield _Table(name, i + 1, lines[i + 1 : end], should)


def _outside_code(lines: Sequence[str]) -> Iterator[tuple[int, str]]:
    """The lines with their numbers, without the blocks of code: there, a mark is an example of how to write one."""
    fence = ""
    for i, line in enumerate(lines):
        start = line.strip()[:3]
        if start in {"```", "~~~"} and fence in {"", start}:
            fence = "" if fence else start
        elif not fence:
            yield i, line.strip()


def _written(root: Path, name: str, wanted: Sequence[str]) -> list[str]:
    """A file of results as the lines of a table in Markdown."""
    rows = {one: [_escaped(value) for value in values] for one, values in _published(root, name).items()}
    shown = wanted or list(rows)
    if {"low", "high"} <= rows.keys():
        ends = ([told(end, value) for value in rows[end]] for end in ("low", "high"))
        rows["interval"] = [NOTHING if NOTHING in both else f"[{both[0]}; {both[1]}]" for both in zip(*ends, strict=True)]
    if missing := [one for one in shown if one not in rows]:
        raise ReportError(f"{RESULTS}/{name}.csv has no column {', '.join(missing)}; it has {', '.join(rows)}")
    cells = [[told(one, value) for value in rows[one]] for one in shown]
    marks = ["---:" if all(is_number(cell) for cell in of_one) else "---" for of_one in cells]
    header = [_escaped(column(one).title) for one in shown]
    return [f"| {' | '.join(row)} |" for row in (header, marks, *zip(*cells, strict=True))]


def _published(root: Path, name: str) -> dict[str, list[str]]:
    """The columns of a file, as they are written, if its run finished and anybody can see the code that it had."""
    parts = PurePosixPath(name).parts
    if name.startswith("/") or ".." in parts:
        raise ReportError(f"{name!r} is not the name of a file inside {RESULTS}")
    file = root.joinpath(RESULTS, *parts[:-1], f"{parts[-1]}.csv")
    text = _text(file, root)
    manifest, status = file.with_name("manifest.json"), file.with_name("status.json")
    if _json(manifest, root).get("clean") is not True:
        raise ReportError(f"{_place(root, manifest)} does not come from a clean commit, so its numbers cannot be published")
    if status.exists() and _json(status, root).get("status") != "finished":
        raise ReportError(f"{_place(root, status)} says that the run did not finish")
    rows = pl.read_csv(text.encode(), infer_schema=False)
    return {one.name: one.fill_null("").to_list() for one in rows}


def _json(file: Path, root: Path) -> dict[str, Any]:
    try:
        return json.loads(_text(file, root))
    except json.JSONDecodeError as error:
        raise ReportError(f"{_place(root, file)}: {error}") from error


def _text(file: Path, root: Path | None = None) -> str:
    try:
        return file.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ReportError(f"{_place(root or file.parent, file)}: there is no such file") from None


def _place(root: Path, file: Path) -> str:
    return file.relative_to(root).as_posix() if file.is_relative_to(root) else str(file)


def _escaped(cell: str) -> str:
    """A name that somebody else chose cannot open a cell, a tag or a link."""
    return re.sub(r"([\\|<>*_`\[\]])", r"\\\1", " ".join(cell.split()))
