"""``docs/metricas.md`` explains every indicator, with the unit and the sense that it has in the code."""

import re
from itertools import product
from pathlib import Path

import pytest

from energypilot.contracts.outcomes import Metric
from energypilot.registry import discover

DOCUMENT = Path(__file__).parents[2] / "docs" / "metricas.md"
UNITS = {
    "money per home and week": "dinero",
    "kWh per home and week": "kWh",
    "kg of CO2 per home and week": "kg",
    "share": "parte",
    "kW": "kW",
    "cycles per battery and week": "ciclos por batería y semana",
    "share of its life per battery and week": "parte de su vida por batería y semana",
    "ms per decision and home, median": "ms por vivienda",
    "ms per decision and home, 95th percentile": "ms por vivienda",
}
ARROWS = {"lower": "↓", "higher": "↑"}


def names(cell: str) -> list[str]:
    """What a first cell names. ``{home,community}_peak`` are two, as in a terminal."""
    found: list[str] = []
    for name in re.findall(r"`([^`]+)`", cell):
        parts = [part.strip("{}").split(",") for part in re.split(r"(\{[^}]+\})", name)]
        found += ["".join(one) for one in product(*parts)]
    return found


def explained() -> dict[str, tuple[str, str, str]]:
    """Formula, unit and trap of everything that has a row in a table."""
    rows = [line.strip().strip("|").split(" | ") for line in DOCUMENT.read_text().splitlines() if line.startswith("| `")]
    assert {len(row) for row in rows} == {4}
    return {name: (row[1].strip(), row[2].strip(), row[3].strip()) for row in rows for name in names(row[0])}


@pytest.mark.parametrize("name", sorted(discover("energypilot.metrics")))
def test_the_indicator_has_its_formula_its_unit_and_its_trap(name: str) -> None:
    metric: Metric = discover("energypilot.metrics")[name].make({})
    formula, unit, trap = explained()[name]

    assert unit == f"{UNITS.get(metric.unit, metric.unit)} {ARROWS[metric.better]}"
    assert len(formula) > 5
    assert len(trap) > 40


def test_so_does_what_comes_from_somewhere_else() -> None:
    assert {"alarms", "gain", "low", "high", "position", "worst_fifth", "won", "failures", "iqm"} <= explained().keys()


def test_the_braces_are_read_as_in_a_terminal() -> None:
    assert names("`{home,community}_excess_{before,after}_rows`, `x`") == [
        "home_excess_before_rows",
        "home_excess_after_rows",
        "community_excess_before_rows",
        "community_excess_after_rows",
        "x",
    ]
