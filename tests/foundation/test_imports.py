"""Which package may import which. The reasons are in docs/decisiones/0002 and the drawing in docs/diagramas."""

import ast
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SOURCE = ROOT / "src" / "energypilot"

# The key does not import any of the values. ``contracts`` imports nobody at all.
KEEPS_AWAY_FROM = {
    "agents": {"simulation", "scenarios", "environment"},
    "networks": {"simulation", "scenarios", "environment"},
    "estimation": {"simulation", "scenarios", "environment"},
    "controllers": {"simulation", "scenarios"},
    "evaluation": {"agents", "training", "commands"},
    "metrics": {"simulation", "controllers", "safety", "agents", "evaluation", "commands"},
    "statistics": {"simulation", "metrics", "evaluation", "commands"},
    "reports": {"simulation", "evaluation", "commands"},
    "training": {"studies", "commands"},
}


def only_from() -> dict[str, str]:
    """The only package that may import each library, as Ruff is told in pyproject.toml."""
    rules = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["ruff"]["lint"]["flake8-tidy-imports"]["banned-api"]
    return {library: "judge" if library == "citylearn" else "sources" for library in rules}


def imported(code: str) -> set[str]:
    """Whole paths of everything the code imports, also inside a function or only for the types."""
    paths: set[str] = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            paths |= {alias.name for alias in node.names}
        if isinstance(node, ast.ImportFrom):
            paths |= {f"{node.module}.{alias.name}" for alias in node.names}
    return paths


def wrong_arrows(source: Path) -> Iterator[str]:
    """Every import of the package in that folder that breaks a rule."""
    for file in sorted(source.rglob("*.py")):
        here = file.relative_to(source).parts[0]
        for path in sorted(imported(file.read_text())):
            library, _, inside = path.partition(".")
            other = inside.partition(".")[0]
            if library == "energypilot" and (
                (here == "contracts" and other != "contracts") or other in KEEPS_AWAY_FROM.get(here, ())
            ):
                yield f"{file.relative_to(source)} imports {path}"
            for banned, owner in only_from().items():
                if f"{path}.".startswith(f"{banned}.") and here != owner:
                    yield f"{file.relative_to(source)} imports {path}"


def test_every_arrow_of_the_package_is_allowed() -> None:
    assert len(list(SOURCE.rglob("*.py"))) > 20
    assert list(wrong_arrows(SOURCE)) == []


@pytest.mark.parametrize(
    ("file", "code"),
    [
        ("contracts/scenario.py", "from energypilot.registry import Settings"),
        ("contracts/scenario.py", "from energypilot import registry"),
        ("agents/sac.py", "import energypilot.simulation.batch"),
        ("networks/heads.py", "from energypilot.environment.actions import decode"),
        ("estimation/importance.py", "from energypilot import scenarios"),
        ("controllers/mpc.py", "def act():\n    from energypilot.simulation.kernel import move_communities"),
        ("controllers/mpc.py", "if TYPE_CHECKING:\n    from energypilot.scenarios.synthetic import build"),
        ("evaluation/match.py", "from energypilot.training.online import train"),
        ("metrics/cost.py", "from energypilot.simulation.batch import BatchSimulator"),
        ("statistics/compare.py", "from energypilot.metrics.cost import COMPONENTS"),
        ("reports/page.py", "from energypilot.commands.evaluate import Evaluation"),
        ("training/online.py", "from energypilot.commands.evaluate import evaluate"),
        ("simulation/batch.py", "from citylearn.energy_model import Battery"),
        ("scenarios/california.py", "from urllib import request"),
        ("scenarios/california.py", "import urllib.request"),
        ("commands/data.py", "import http.client"),
        ("registry.py", "from socket import create_connection"),
        ("judge/simulator.py", "import requests"),
    ],
)
def test_a_wrong_arrow_is_told(tmp_path: Path, file: str, code: str) -> None:
    path = tmp_path / file
    path.parent.mkdir(exist_ok=True)
    path.write_text(code)

    (told,) = wrong_arrows(tmp_path)

    assert told.startswith(f"{file} imports ")


@pytest.mark.parametrize(
    ("file", "code"),
    [
        ("contracts/scenario.py", "from energypilot.contracts.arrays import Floats\nimport numpy as np"),
        ("controllers/learned.py", "from energypilot.environment.actions import decode"),
        ("oracles/best_plan.py", "from energypilot.simulation.batch import BatchSimulator"),
        ("judge/simulator.py", "from citylearn.citylearn import CityLearnEnv"),
        ("sources/citylearn_2022.py", "import urllib.request"),
        ("scenarios/california.py", "from urllib.parse import quote"),
    ],
)
def test_a_right_arrow_is_not(tmp_path: Path, file: str, code: str) -> None:
    path = tmp_path / file
    path.parent.mkdir()
    path.write_text(code)

    assert list(wrong_arrows(tmp_path)) == []


def test_ruff_knows_the_libraries_that_open_connections() -> None:
    assert {"socket", "http", "urllib.request", "requests", "httpx", "citylearn"} <= set(only_from())
