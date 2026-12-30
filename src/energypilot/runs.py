"""One folder for each run, with everything needed to know where its results come from."""

import hashlib
import json
import os
import resource
import shlex
import sys
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter

from pydantic import JsonValue

from energypilot import provenance
from energypilot.config import ConfigError
from energypilot.contracts.scenario import ScenarioBank
from energypilot.registry import Settings


def write_whole(path: Path, write: Callable[[Path], object]) -> None:
    """Let ``write`` fill a file with another name and give it its own at the end. A cut never leaves half a file."""
    draft = path.with_name(f"{path.name}.part")
    try:
        write(draft)
        with draft.open("rb") as file:
            os.fsync(file.fileno())
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def write_json(path: Path, value: JsonValue) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    write_whole(path, lambda draft: draft.write_text(text, encoding="utf-8"))


@contextmanager
def recorded(
    name: str,
    config: Settings,
    runs: Path,
    *,
    seeds: Sequence[int] = (),
    banks: Sequence[ScenarioBank] = (),
) -> Generator[Path]:
    """Open a new folder inside ``runs`` and give its path. At the end it says whether the run finished or why not."""
    settings, words = config.model_dump(mode="json"), ["energypilot", *sys.argv[1:]]
    for word in (*words, str(runs)):
        try:
            word.encode()
        except UnicodeEncodeError:  # Linux takes any bytes for a name, and neither JSON nor Parquet do
            raise ConfigError(f"{word}: the name of a file or folder has to be valid UTF-8") from None
    began, folder = perf_counter(), _new_folder(runs, name, settings)
    manifest: dict[str, JsonValue] = {
        "command": shlex.join(words),
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        **provenance.source(),
        "seeds": list(seeds),
        "banks": [{"name": bank.name, "split": bank.split, "fingerprint": bank.fingerprint} for bank in banks],
        "precision": "float64",
        "versions": dict(provenance.versions()),
        **provenance.machine(),
    }
    write_json(folder / "config.json", settings)
    write_json(folder / "manifest.json", manifest)
    write_json(folder / "status.json", {"status": "running"})
    status: dict[str, JsonValue] = {"status": "finished"}
    pace = provenance.Pace()
    try:
        with pace:
            yield folder
    except BaseException as error:
        status = {"status": "failed", "reason": f"{type(error).__name__}: {error}".removesuffix(": ")}
        raise
    finally:
        spent: dict[str, JsonValue] = {
            "duration_s": round(perf_counter() - began, 3),
            "frequency_ghz": pace.mean_ghz and round(pace.mean_ghz, 3),
            "memory_mb": _most_memory(resource.RUSAGE_SELF),
            "largest_child_mb": _most_memory(resource.RUSAGE_CHILDREN),  # of the processes that it started, one by one
        }
        write_json(folder / "manifest.json", manifest | spent)
        write_json(folder / "status.json", status)


def _most_memory(whose: int) -> int:
    return resource.getrusage(whose).ru_maxrss // 1024  # Linux gives it in KiB


def _new_folder(runs: Path, name: str, settings: dict[str, JsonValue]) -> Path:
    """``<date>-<time>-<name>-<fingerprint of the settings>``, with a number behind if somebody was faster."""
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    wanted = f"{datetime.now().astimezone():%Y%m%d-%H%M%S}-{name}-{fingerprint}"
    runs.mkdir(parents=True, exist_ok=True)
    folder, attempt = runs / wanted, 1
    while True:
        try:
            folder.mkdir()  # not its parents: a link to a disk that is not mounted "exists" too, and no other name would help
        except FileExistsError:
            attempt += 1
            folder = runs / f"{wanted}-{attempt}"
        else:
            return folder
