"""Files of results, read so that an error always begins with the name of the one that caused it."""

import json
from pathlib import Path
from typing import Any

import polars as pl

from energypilot.reports import ReportError


def text_of(file: Path, name: str, *, lost: str = "") -> str:
    """``name`` is how the error calls the file, and ``lost`` what it says besides when there is none."""
    try:
        return file.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ReportError(f"{name}: there is no such file{lost}") from None
    except UnicodeDecodeError as error:
        raise ReportError(f"{name}: {error}") from None


def json_of(file: Path, name: str, *, lost: str = "") -> dict[str, Any]:
    try:
        return json.loads(text_of(file, name, lost=lost))
    except json.JSONDecodeError as error:
        raise ReportError(f"{name}: {error}") from None


def csv_of(file: Path, name: str, *, lost: str = "", as_written: bool = False) -> pl.DataFrame:
    """With ``as_written``, every value stays as text, with the digits that it has in the file."""
    text = text_of(file, name, lost=lost)
    try:
        return pl.read_csv(text.encode(), infer_schema=not as_written, infer_schema_length=None)
    except pl.exceptions.PolarsError as error:
        raise ReportError(f"{name}: {error}") from None
