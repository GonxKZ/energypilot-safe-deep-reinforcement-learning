"""What each source declares. Whoever adds one gets these tests for free."""

import re
from collections.abc import Mapping

import pytest

from energypilot.config import data_folder
from energypilot.registry import discover
from energypilot.sources.base import Source

SOURCES: Mapping[str, Source] = {name: component.make({}) for name, component in discover("energypilot.sources").items()}


@pytest.mark.parametrize("source", SOURCES.values(), ids=SOURCES)
def test_a_source_says_what_it_brings_and_on_what_terms(source: Source) -> None:
    paths = [file.path for file in source.files]

    assert paths
    assert len({path.casefold() for path in paths}) == len(paths)  # some disks do not tell capitals apart
    assert all(file.size > 0 for file in source.files)
    assert re.fullmatch(r"[^()]+ \(https://\S+\)(; [^()]+ \(https://\S+\))*", source.license)
    assert "https://doi.org/" in source.citation


@pytest.mark.parametrize(
    ("name", "files", "megabytes", "one"),
    [
        ("citylearn-2022", 21, 7.0, "Building_1.csv"),
        ("norway-sessions", 2, 3.1, "Dataset2_user_predictions.csv"),
        ("pt-rec-30", 370, 83.9, "deferrables/DEF-M002-01_profiles.parquet"),
    ],
)
def test_the_sources_of_the_main_scenario(name: str, files: int, megabytes: float, one: str) -> None:
    offered = SOURCES[name].files

    assert len(offered) == files
    assert sum(file.size for file in offered) / 1e6 == pytest.approx(megabytes, abs=0.05)
    assert one in {file.path for file in offered}


def test_an_address_says_the_exact_edition() -> None:
    """A branch or a tag can move. A commit cannot."""
    addresses = [file.url for name in ("citylearn-2022", "pt-rec-30") for file in SOURCES[name].files]

    assert all("/bbfdea837ee63d15f924c1790f43b1388c0002b2/" in address for address in addresses)


@pytest.mark.integration
@pytest.mark.parametrize("name", SOURCES)
def test_the_files_of_this_machine_are_the_published_ones(name: str) -> None:
    folder = data_folder() / name
    if not folder.exists():
        pytest.skip(f"{folder} is not here: run energypilot data fetch {name}")

    assert SOURCES[name].verify(folder) == []
