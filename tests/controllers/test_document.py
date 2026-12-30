"""The guide of the predictive control writes its problem with the names of the code."""

import re
from dataclasses import fields

from energypilot.controllers._program import Unknowns
from energypilot.controllers.mpc import MpcSettings
from tests.foundation.test_documents import ROOT, exists

GUIDE = (ROOT / "docs" / "control-predictivo.md").read_text(encoding="utf-8")


def test_the_guide_uses_the_names_of_the_code() -> None:
    names = set(re.findall(r"`([^`\n]+)`", GUIDE))

    assert [name for name in sorted(names) if not exists(name)] == []


def test_the_guide_explains_every_unknown_and_writes_it_in_the_problem() -> None:
    table = set(re.findall(r"`(\w+)`", "".join(re.findall(r"^\| `.*$", GUIDE, re.MULTILINE))))
    problem = set(re.findall(r"\w+", GUIDE.partition("```text\n")[2].partition("```")[0]))

    names = {field.name for field in fields(Unknowns)}
    assert names <= table
    assert names <= problem


def test_the_guide_tells_the_usual_value_of_every_price() -> None:
    usual = MpcSettings()

    for name in ("missing_price", "excess_price", "final_value"):
        number = f"{getattr(usual, name):g}".replace(".", ",")
        assert re.search(rf"`{name}`[^|\n]*\b{number}\b", GUIDE), f"{name} is {number}, and the guide does not say so"
