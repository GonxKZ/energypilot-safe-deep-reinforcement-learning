"""The package works without its repository, as whoever only downloads the wheel gets it."""

import subprocess
from pathlib import Path

import pytest

from tests.conftest import Run

ROOT = Path(__file__).parents[2]


def launch(*words: str | Path, folder: Path, minutes: float = 10) -> str:
    """What a command prints. It has to end well and in time."""
    done = subprocess.run(
        [str(word) for word in words], cwd=folder, capture_output=True, text=True, timeout=60 * minutes, check=False
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.fixture(scope="module")
def program(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Folder with the programs of a new environment where only the wheel and its dependencies are installed."""
    place = tmp_path_factory.mktemp("installed")
    launch("uv", "build", "--wheel", "--out-dir", place, folder=ROOT)
    locked = ("--frozen", "--no-default-groups", "--no-emit-project", "--no-hashes", "--quiet")
    launch("uv", "export", *locked, "--output-file", place / "locked.txt", folder=ROOT)
    launch("uv", "venv", "--python", "3.12", place / "environment", folder=place)
    (wheel,) = place.glob("*.whl")
    launch("uv", "pip", "install", "--python", place / "environment", "--constraint", place / "locked.txt", wheel, folder=place)
    return place / "environment" / "bin"


@pytest.mark.integration
def test_the_demo_says_the_same_in_an_empty_folder_and_in_less_than_a_minute(program: Path, run: Run, tmp_path: Path) -> None:
    told = launch(program / "energypilot", "demo", folder=tmp_path, minutes=1)

    assert told == run("demo")[1]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.integration
def test_pytorch_is_not_even_installed(program: Path, tmp_path: Path) -> None:
    found = launch(program / "python", "-c", "from importlib.util import find_spec; print(find_spec('torch'))", folder=tmp_path)

    assert found.strip() == "None"
