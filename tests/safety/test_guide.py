"""The guide and the drawing say the same as the code: the signals, what each one does, the settings and the names."""

import json
import re
from pathlib import Path

import pytest

from energypilot.outcomes.budgets import Budgets
from energypilot.safety import projection, shield
from energypilot.safety._alarms import WATT
from energypilot.safety.multipliers import MultiplierSettings
from energypilot.safety.shield import MOST_BREACHES, MOST_DRIFT, TIMES_THE_USUAL, Shield, ShieldSettings
from tests.foundation.test_documents import exists

ROOT = Path(__file__).parents[2]
GUIDE = (ROOT / "docs" / "seguridad-de-control.md").read_text()
DRAWING = ROOT / "docs" / "diagramas" / "filtro-y-escudo.workflow.json"

ROWS = [[cell.strip().strip("`") for cell in line.split("|")[1:-1]] for line in GUIDE.splitlines() if line.startswith("| `")]
SIGNALS = {row[0]: (row[1], row[2], row[3]) for row in ROWS if len(row) == 4}


def test_every_name_is_in_the_code() -> None:
    names = set(re.findall(r"`([\w./]+)`", GUIDE)) - {"null"}
    configured = {file.name for file in (ROOT / "configs" / "safety").iterdir()}

    assert {"requested_kw", "safety/_nearest.py", "common", "cut", "deadline.yaml"} <= names
    assert [name for name in sorted(names - configured) if not exists(name)] == []


def test_the_table_has_every_signal_with_its_effect() -> None:
    code = "".join(Path(module.__file__ or "").read_text() for module in (projection, shield))
    watched = dict(re.findall(r'"(\w+)", "(count|warn|fallback)"', code)) | dict.fromkeys(Budgets.model_fields, "fallback")

    assert {signal: effect for signal, (_, effect, _) in SIGNALS.items()} == watched


def test_the_table_has_every_setting() -> None:
    assert {setting for *_, setting in SIGNALS.values() if setting} == set(ShieldSettings.model_fields)


@pytest.mark.parametrize(
    ("signal", "said"),
    [
        ("residual", f"{1e3 * WATT:g} W"),
        ("distance", f"{ShieldSettings().most_distance_kw:g} kW"),
        ("equipment", f"{100 * MOST_DRIFT:g} %"),
        ("interventions", {3: "triple"}[TIMES_THE_USUAL]),
    ],
)
def test_the_table_has_the_thresholds_of_the_code(signal: str, said: str) -> None:
    assert said in SIGNALS[signal][0]


def test_the_guide_tells_how_many_rows_are_kept() -> None:
    assert f"{MOST_BREACHES:,}".replace(",", ".") in GUIDE


def test_the_formula_of_the_price_names_every_setting() -> None:
    (formula,) = re.findall(r"```text\n(.+?)```", GUIDE, re.DOTALL)

    assert [name for name in MultiplierSettings.model_fields if name not in formula] == []


def test_the_drawing_uses_the_names_of_the_code_and_is_the_picture_of_the_guide() -> None:
    drawn = json.loads(DRAWING.read_text())
    picture = DRAWING.with_name("filtro-y-escudo.svg").read_text()
    names = {node["label"] for node in drawn["nodes"]} | {lane["label"].rpartition(": ")[2] for lane in drawn["lanes"]}

    assert {"project", "advance", "alarms"} <= names
    assert {"rule", "observe", "alarms"} <= names & set(dir(Shield))
    assert [node["label"] for node in drawn["nodes"] if node["label"] not in picture] == []
