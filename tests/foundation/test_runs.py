"""The folder of a run: complete if it finishes, and honest if it does not."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue

from energypilot import provenance
from energypilot.registry import Settings
from energypilot.runs import recorded, write_json, write_whole
from tests.conftest import Run
from tests.contracts.banks import still_bank


class Paint(Settings):
    colour: str = "red"


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def test_a_finished_run_tells_everything_about_itself(tmp_path: Path) -> None:
    with recorded("paint", Paint(), tmp_path, seeds=[3], banks=[still_bank()]) as folder:
        assert read(folder / "status.json") == {"status": "running"}
        write_whole(folder / "result.txt", lambda path: path.write_text("done"))

    assert sorted(file.name for file in folder.iterdir()) == ["config.json", "manifest.json", "result.txt", "status.json"]
    assert read(folder / "status.json") == {"status": "finished"}
    assert read(folder / "config.json") == {"colour": "red"}
    manifest = read(folder / "manifest.json")
    assert manifest["seeds"] == [3]
    assert manifest["banks"] == [{"name": "still", "split": "synthetic", "fingerprint": "0" * 64}]
    assert manifest["versions"] == provenance.versions()
    assert manifest["command"].startswith("energypilot")
    assert manifest["precision"] == "float64"
    assert manifest["duration_s"] >= 0
    assert manifest["memory_mb"] > 1
    assert {"started", "commit", "clean", "processor", "cores", "gpus", "frequency_ghz"} < set(manifest)


def test_what_is_measured_meanwhile_goes_with_the_rest(tmp_path: Path) -> None:
    measured: dict[str, JsonValue] = {}

    with recorded("paint", Paint(), tmp_path, measured=measured) as folder:
        measured["brushes"] = 3

    assert read(folder / "manifest.json")["brushes"] == 3


@pytest.mark.parametrize("clean", [True, False, None])
def test_a_run_with_changes_without_commit_is_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean: bool | None) -> None:
    monkeypatch.setattr(provenance, "source", lambda: {"commit": "0123abc", "clean": clean})

    with recorded("paint", Paint(), tmp_path) as folder:
        pass

    assert read(folder / "manifest.json")["commit"] == "0123abc"
    assert read(folder / "manifest.json")["clean"] is clean


@pytest.mark.parametrize("error", [ValueError("the brush broke"), KeyboardInterrupt()])
def test_a_run_that_stops_says_why(tmp_path: Path, error: BaseException) -> None:
    with pytest.raises(type(error)), recorded("paint", Paint(), tmp_path):
        raise error

    (folder,) = tmp_path.iterdir()
    assert read(folder / "status.json") == {"status": "failed", "reason": f"{type(error).__name__}: {error}".removesuffix(": ")}
    assert read(folder / "manifest.json")["duration_s"] >= 0


def test_the_name_has_the_date_the_command_and_the_configuration(tmp_path: Path) -> None:
    names: list[str] = []
    for paint in (Paint(), Paint(), Paint(colour="blue")):
        with recorded("paint", paint, tmp_path) as folder:
            names.append(folder.name)

    assert len(set(names)) == 3  # also when two begin in the same second
    first, again, other = (name.split("-") for name in names)
    assert len(first[0]) == 8
    assert first[0].isdecimal()
    assert first[2] == "paint"
    assert first[3] == again[3] != other[3]


@pytest.mark.parametrize("where", ["--config", "--output", "ENERGYPILOT_RUNS"])
def test_a_name_that_is_not_text_is_refused_before_anything_is_written(
    run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Old disks have names in Latin-1, and Linux takes them."""
    strange = os.fsdecode(os.fsencode(tmp_path) + b"/Pe\xf1iscola")
    usual = Path(__file__).parents[2] / "configs" / "demo.yaml"
    paths = {"--config": str(usual), "--output": str(tmp_path / "runs")}
    if where == "--config":
        Path(strange).write_bytes(usual.read_bytes())
    if where == "ENERGYPILOT_RUNS":
        monkeypatch.setenv(where, strange)
        del paths["--output"]
    else:
        paths[where] = strange

    code, told, errors = run("evaluate", *(word for pair in paths.items() for word in pair))

    assert (code, told) == (2, "")
    assert errors == f"error: {tmp_path}/Pe\\udcf1iscola: the name of a file or folder has to be valid UTF-8\n"
    assert [path for path in tmp_path.iterdir() if path.is_dir()] == []


@pytest.mark.parametrize("inside", ["", "runs"])
def test_a_link_to_a_disk_that_is_not_there_is_told_and_not_tried_forever(tmp_path: Path, inside: str) -> None:
    link = tmp_path / "disk"
    link.symlink_to(tmp_path / "not-mounted")

    # In a program of its own, because the fault that this looks for is one that never ends.
    command = [sys.executable, "-m", "energypilot", "demo", "--output", str(link / inside)]
    done = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)

    assert (done.returncode, done.stdout) == (1, "")
    assert done.stderr.startswith("error: ")
    assert done.stderr.endswith(f"'{link}'\n")
    assert done.stderr.count("\n") == 1


def test_a_cut_while_writing_leaves_what_there_was(tmp_path: Path) -> None:
    kept, new = tmp_path / "scores.txt", tmp_path / "new.txt"
    kept.write_text("the last good one")
    for path in (kept, new):
        code = f"""
import os, signal
from pathlib import Path
from energypilot.runs import write_whole

def half(path):
    with path.open("w") as file:
        file.write("the first ha")
        file.flush()
        os.kill(os.getpid(), signal.SIGKILL)

write_whole(Path({str(path)!r}), half)
"""
        assert subprocess.run([sys.executable, "-c", code], check=False).returncode == -signal.SIGKILL

    assert kept.read_text() == "the last good one"
    assert not new.exists()


def test_after_a_cut_the_same_file_can_be_written_again(tmp_path: Path) -> None:
    (tmp_path / "scores.json.part").write_text("the first ha")

    write_json(tmp_path / "scores.json", {"cost": 1.5})

    assert read(tmp_path / "scores.json") == {"cost": 1.5}
    assert [file.name for file in tmp_path.iterdir()] == ["scores.json"]


def test_a_writer_that_fails_leaves_nothing_behind(tmp_path: Path) -> None:
    def broken(path: Path) -> None:
        path.write_text("the first ha")
        raise OSError("no space left")

    with pytest.raises(OSError, match="no space left"):
        write_whole(tmp_path / "scores.txt", broken)

    assert list(tmp_path.iterdir()) == []
