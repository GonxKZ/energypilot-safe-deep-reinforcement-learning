"""The documents say the same as the code: what the commands print, the names, the links and the arrows of the drawing."""

import json
import re
import shlex
from pathlib import Path

import pytest

from energypilot.outcomes.reward import RewardSettings
from energypilot.registry import FOLDERS
from energypilot.scenarios.synthetic import MOST_ROWS, SyntheticSettings
from tests.conftest import Run
from tests.foundation.test_imports import SOURCE, imported

ROOT = Path(__file__).parents[2]
DOCUMENTS = [file for file in sorted(ROOT.glob("*.md")) + sorted(ROOT.glob("docs/**/*.md")) if file.name != "CHANGELOG.md"]
CODE = "\n".join(file.read_text() for file in sorted(SOURCE.rglob("*.py")))

SHOWN = re.findall(r"^```console\n\$ uv run energypilot (.+)\n([^`]+)^```$", (ROOT / "README.md").read_text(), re.MULTILINE)


def test_the_readme_shows_the_demo() -> None:
    assert "demo" in [words for words, _ in SHOWN]


@pytest.mark.parametrize(("words", "shown"), SHOWN, ids=[words for words, _ in SHOWN])
def test_a_command_prints_what_the_readme_shows(
    run: Run, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, words: str, shown: str
) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("ENERGYPILOT_RUNS", str(tmp_path))

    code, printed, _ = run(*shlex.split(words))

    assert code == 0
    assert shown in printed


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda file: str(file.relative_to(ROOT)))
def test_every_link_to_a_file_leads_somewhere(document: Path) -> None:
    targets = [target.partition("#")[0] for target in re.findall(r"\]\(([^)\s]+)\)", document.read_text())]
    lost = [target for target in targets if target and "://" not in target and not (document.parent / target).exists()]

    assert lost == []


def test_every_target_of_make_that_somebody_names_exists() -> None:
    settings = [file for pattern in ("*.toml", ".*.yaml", ".github/**/*.y*ml", ".semgrep/*.yaml") for file in ROOT.glob(pattern)]
    there = set(re.findall(r"^([a-z]+):", (ROOT / "Makefile").read_text(), re.MULTILINE))
    named = {
        (target, str(file.relative_to(ROOT)))
        for file in [*DOCUMENTS, *settings]
        for target in re.findall(r"(?:`|^|run: )make ([a-z]+)", file.read_text(), re.MULTILINE)
    }

    assert {"setup", "check", "security"} <= {target for target, _ in named}
    assert [found for found in sorted(named) if found[0] not in there] == []


def broken_formulas(text: str) -> list[str]:
    """Formulas that GitHub would spoil: outside ```math and $`...`$, it reads the backslashes and underscores as Markdown."""
    inline = re.findall(r"(?<![`$])\$(?![`$])([^$\n]+)\$", re.sub(r"```.*?```", "", text, flags=re.DOTALL))
    return re.findall(r"\$\$.*", text) + [formula for formula in inline if re.search(r"\\[^\w\s]|\W_", formula)]


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda file: str(file.relative_to(ROOT)))
def test_github_shows_the_formulas_whole(document: Path) -> None:
    assert broken_formulas(document.read_text()) == []


def test_a_formula_that_github_would_spoil_is_told() -> None:
    assert broken_formulas(r"$$x = 1$$ and $a\,b$ and $x^{0}_b$") == [r"$$x = 1$$ and $a\,b$ and $x^{0}_b$", r"a\,b", "x^{0}_b"]
    assert broken_formulas("$x_t$, $`x^{0}_b\\,c`$ and\n```math\nx\\,\\{y\\}\n```") == []


def exists(name: str) -> bool:
    """Whether the code has that name: a file, or words that are all written somewhere in the package."""
    if "/" in name:
        return (SOURCE / name).exists() or (ROOT / name).exists()
    return all(re.search(rf"(?<![\w-]){re.escape(part)}(?![\w-])", CODE) for part in name.removesuffix("()").split("."))


def test_the_formulation_uses_the_names_of_the_code() -> None:
    names = set(re.findall(r"(?<!\$)`([^`\n]+)`(?!\$)", (ROOT / "docs" / "formulacion.md").read_text()))

    assert {"battery_kwh", "Order", "limits()", "service_kwh", "request_kwh", "correction"} <= names
    assert [name for name in sorted(names) if not exists(name)] == []


def test_the_formulation_tells_the_usual_value_of_every_price() -> None:
    lines = (ROOT / "docs" / "formulacion.md").read_text().splitlines()
    community = SyntheticSettings()
    usual = {name: getattr(community, name) for name in ("wear_price", "peak_price", "peak_floor_kw")}

    for name, value in (usual | RewardSettings().model_dump()).items():
        number = f"{value:g}".replace(".", ",")
        told = [line for line in lines if f"`{name}`" in line and re.search(rf"(?<![\d,]){number}(?![\d,])", line)]
        assert told, f"{name} is {number}, and the document does not say so"


def test_the_security_notes_tell_the_largest_community() -> None:
    assert f"{MOST_ROWS:,}".replace(",", ".") in (ROOT / "SECURITY.md").read_text()


def test_a_name_that_the_code_does_not_have_is_told() -> None:
    assert exists("Flows.net_kw")
    assert exists("simulation/kernel.py")
    assert not exists("Flows.power_of_nothing")
    assert not exists("simulation/other.py")


DRAWING = ROOT / "docs" / "diagramas" / "modulos.architecture.json"


def imports(package: str) -> set[str]:
    """The other modules of ``energypilot`` that a package, or a file of its first level, imports."""
    place = SOURCE / package
    files = sorted(place.rglob("*.py")) if place.is_dir() else [place.with_suffix(".py")]
    paths = {path.split(".")[1] for file in files for path in imported(file.read_text()) if path.startswith("energypilot.")}
    return paths - {package}


def leads(start: str, end: str, boxes: set[str]) -> bool:
    """Whether one imports the other, by itself or through modules that have no box of their own in the drawing."""
    waiting, seen = [start], {start}
    while waiting:
        used = imports(waiting.pop()) - seen
        if end in used:
            return True
        seen |= used
        waiting += used - boxes
    return False


def test_every_arrow_of_the_drawing_is_an_import() -> None:
    drawn = json.loads(DRAWING.read_text())
    boxes = {box["id"] for box in drawn["components"]}
    arrows = [(arrow["from"], arrow["to"], arrow.get("variant")) for arrow in drawn["connections"]]

    assert arrows
    for start, end, variant in arrows:
        # The registry imports nothing by its name: it reads the folders of the components. That arrow is a dashed one.
        found = end in FOLDERS if (start, variant) == ("registry", "dashed") else leads(start, end, boxes)
        assert found, f"{start} does not use {end}"
    for region in drawn["boundaries"]:
        assert all("contracts" in imports(package) for package in region["wraps"])


def test_an_arrow_does_not_jump_over_another_box() -> None:
    assert leads("commands", "simulation", {"commands", "simulation"})  # through ``evaluation``
    assert not leads("commands", "simulation", {"commands", "simulation", "evaluation"})
    assert not leads("contracts", "commands", set())


def test_the_picture_comes_from_the_drawing() -> None:
    picture = DRAWING.with_name("modulos.svg").read_text(encoding="utf-8")
    boxes = json.loads(DRAWING.read_text())["components"]

    assert [box["label"] for box in boxes if box["label"] not in picture] == []
