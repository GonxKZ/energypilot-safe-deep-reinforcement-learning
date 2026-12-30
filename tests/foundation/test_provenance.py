"""Where a result comes from: the commit, the libraries and the machine."""

import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import pytest

from energypilot import provenance


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A package in a repository of its own, with everything committed."""
    # The settings and hooks of whoever runs the tests have nothing to do here.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    folder = tmp_path / "src" / "package"
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text("VALUE = 1\n")
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", ".")
    git(tmp_path, "-c", "user.name=Nobody", "-c", "user.email=nobody@example.org", "commit", "--quiet", "--message", "First")
    return folder


def git(folder: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", folder, *arguments], check=True, capture_output=True, text=True).stdout.strip()


def test_the_commit_is_that_of_the_repository_of_the_code(package: Path) -> None:
    assert provenance.source(package) == {"commit": git(package, "rev-parse", "HEAD"), "clean": True}


def test_a_change_without_commit_is_marked(package: Path) -> None:
    (package / "__init__.py").write_text("VALUE = 2\n")

    assert provenance.source(package) == {"commit": git(package, "rev-parse", "HEAD"), "clean": False}


def test_so_is_a_file_that_git_does_not_know(package: Path) -> None:
    (package.parent.parent / "my-settings.yaml").write_text("seed: 3\n")

    assert provenance.source(package)["clean"] is False


def test_and_it_is_marked_even_if_whoever_runs_it_told_git_to_hide_such_files(package: Path) -> None:
    git(package, "config", "status.showUntrackedFiles", "no")
    (package / "my_rule.py").write_text("VALUE = 3\n")

    assert provenance.source(package)["clean"] is False


def test_installed_inside_another_project_it_does_not_borrow_its_commit(package: Path) -> None:
    installed = package.parent.parent / ".venv" / "energypilot"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("VALUE = 1\n")

    assert provenance.source(installed) == {"commit": None, "clean": None}


def test_without_repository_or_without_git_the_commit_is_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "__init__.py").touch()
    assert provenance.source(tmp_path) == {"commit": None, "clean": None}

    monkeypatch.setenv("PATH", "")
    assert provenance.source(tmp_path) == {"commit": None, "clean": None}


def test_versions_are_those_of_what_the_package_needs_and_is_installed() -> None:
    versions = provenance.versions()

    assert versions["python"] == sys.version.split()[0]
    for name in ("energypilot", "numpy", "numba", "polars", "citylearn", "pydantic"):
        assert versions[name] == version(name)
    assert "pytest" not in versions


def test_the_machine_has_a_processor_and_maybe_gpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card = tmp_path / "0000:01:00.0"
    card.mkdir()
    (card / "information").write_text("Model: \t\t NVIDIA GeForce RTX 4060\nIRQ:   \t\t 170\n")

    monkeypatch.setattr(provenance, "NVIDIA", tmp_path)
    machine = provenance.machine()
    assert machine["processor"]
    assert isinstance(machine["cores"], int)
    assert machine["gpus"] == ["NVIDIA GeForce RTX 4060"]

    monkeypatch.setattr(provenance, "NVIDIA", tmp_path / "nothing")
    assert provenance.machine()["gpus"] == []


def test_the_memory_is_that_of_the_process_and_not_of_whoever_started_it() -> None:
    """Linux gives a new process the highest mark of its parent, and ``getrusage`` would tell that one."""
    ballast = b"x" * (200 * 2**20)

    told = subprocess.run(
        [sys.executable, "-c", "from energypilot import provenance; print(provenance.memory_mb())"],
        check=True,
        capture_output=True,
        text=True,
    )

    mine = provenance.memory_mb()
    assert mine is not None
    assert mine >= len(ballast) // 2**20
    assert 1 < int(told.stdout) < mine / 2


def test_a_system_that_does_not_tell_its_memory_is_not_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance, "STATUS", tmp_path / "nothing")

    assert provenance.memory_mb() is None


def test_the_mean_frequency_is_that_of_the_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    readings = iter([1.0, 2.0, 3.0])
    monkeypatch.setattr(provenance, "frequency_ghz", lambda: next(readings, 2.0))

    with provenance.Pace(every_s=0.001) as pace:
        time.sleep(0.05)

    assert pace.mean_ghz == pytest.approx(2.0)


def test_a_system_that_does_not_tell_its_frequency_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance, "CORES", Path("/nothing"))
    assert provenance.frequency_ghz() is None

    with provenance.Pace(every_s=0.001) as pace:
        time.sleep(0.01)

    assert pace.mean_ghz is None


def test_the_frequency_is_that_of_the_core_in_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    allowed = os.sched_getaffinity(0)
    for core in allowed:
        folder = tmp_path / f"cpu{core}" / "cpufreq"
        folder.mkdir(parents=True)
        (folder / "scaling_cur_freq").write_text(f"{1_000_000 + core}\n")
    monkeypatch.setattr(provenance, "CORES", tmp_path)

    os.sched_setaffinity(0, {max(allowed)})
    try:
        assert provenance.frequency_ghz() == pytest.approx(1 + max(allowed) / 1e6, abs=1e-9)
    finally:
        os.sched_setaffinity(0, allowed)
