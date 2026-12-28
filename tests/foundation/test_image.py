"""The image runs the demo without network, without privileges and without compiling the physics again."""

import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tests.conftest import Order

type Box = Callable[..., str]


def docker(*words: str) -> str:
    done = subprocess.run(["docker", *words], capture_output=True, text=True, timeout=900, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout + done.stderr


@pytest.fixture(scope="module")
def box() -> Iterator[Box]:
    """Run a new container of the image, always without network and with little memory: ``box(*options, arguments=(...))``."""
    docker("build", "--tag", "energypilot-test", str(Path(__file__).parents[2]))

    def run(*options: str, arguments: tuple[str, ...] = ()) -> str:
        return docker("run", "--rm", "--network", "none", "--memory", "512m", *options, "energypilot-test", *arguments)

    yield run
    docker("image", "rm", "energypilot-test")


@pytest.mark.integration
def test_it_says_the_same_as_the_program(box: Box, order: Order) -> None:
    assert box() == order("demo")[1]


@pytest.mark.integration
def test_it_does_not_run_as_root(box: Box) -> None:
    assert box("--entrypoint", "id", arguments=("--user",)).strip() == "10001"


@pytest.mark.integration
def test_it_also_runs_where_nothing_can_be_written(box: Box, order: Order) -> None:
    assert box("--read-only") == order("demo")[1]


@pytest.mark.integration
def test_the_physics_is_already_compiled(box: Box) -> None:
    told = [line for line in box("--env", "NUMBA_DEBUG_CACHE=1").splitlines() if line.startswith("[cache]")]

    assert any("data loaded from" in line for line in told)
    assert not any("saved to" in line for line in told)
