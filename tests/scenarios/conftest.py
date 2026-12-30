"""Where the banks of the tests come from: files with invented numbers or, if they are on this machine, the published ones."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from energypilot.config import data_folder
from energypilot.contracts.scenario import ScenarioBank
from energypilot.registry import Choice
from energypilot.scenarios._gate import test_split_open as split_open  # with its own name, pytest would run it as a test
from energypilot.sources import citylearn_2022, norway_sessions, pt_rec_30
from energypilot.sources.base import Download
from tests.scenarios.invented import write

SOURCES = {"citylearn-2022": citylearn_2022, "norway-sessions": norway_sessions, "pt-rec-30": pt_rec_30}


@dataclass(frozen=True)
class Data:
    """The files that the sources read during a test, and the banks that the tests of its file have already built."""

    real: bool
    built: dict[str, ScenarioBank]

    def bank(self, *, name: str = "california-2022", **settings: Any) -> ScenarioBank:
        """The bank with those settings. If it is of the test split, without its prices."""
        choice = Choice.from_raw({"name": name, "settings": settings})
        key = choice.model_dump_json()
        if key not in self.built:
            with split_open("check"):
                self.built[key] = choice.make("energypilot.scenarios")
        return self.built[key]


@pytest.fixture(scope="module")
def built() -> dict[str, ScenarioBank]:
    """The banks of a file of tests. The next file starts again, because those to train take hundreds of megabytes."""
    return {}


@pytest.fixture(scope="session")
def invented_files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Download]]:
    folder = tmp_path_factory.mktemp("invented")
    return folder, write(folder)


@pytest.fixture
def published(built: dict[str, ScenarioBank]) -> Data:
    """What only the published files can show. Whoever asks for it has the mark ``integration``."""
    for name in SOURCES:
        if not (data_folder() / name).exists():
            pytest.skip(f"{data_folder() / name} is not here: run energypilot data fetch {name}")
    return Data(real=True, built=built)


@pytest.fixture(params=["invented", pytest.param("published", marks=pytest.mark.integration)])
def data(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, built: dict[str, ScenarioBank]) -> Data:
    """Whoever asks for it runs twice: with the invented files and, under the mark ``integration``, with the published ones."""
    if request.param == "published":
        return request.getfixturevalue("published")
    folder, sources = request.getfixturevalue("invented_files")
    monkeypatch.setenv("ENERGYPILOT_DATA", str(folder))
    for name, module in SOURCES.items():
        monkeypatch.setattr(module, "SOURCE", sources[name])
    return Data(real=False, built=built)
