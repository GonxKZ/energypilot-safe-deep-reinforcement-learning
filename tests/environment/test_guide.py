"""The document of the environment says the same as the code: every example runs, and every number of a policy is explained."""

import re
from pathlib import Path
from runpy import run_path

import pytest

from energypilot.environment.observation import Features, ObservationSettings

GUIDE = (Path(__file__).parents[2] / "docs" / "entorno.md").read_text()
EXAMPLES = "\n".join(re.findall(r"^```python\n(.*?)^```$", GUIDE, re.MULTILINE | re.DOTALL))


def test_the_examples_run_one_after_another(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "example.py"
    script.write_text(EXAMPLES)

    run_path(str(script))

    printed = capsys.readouterr().out
    assert "torch.Size([16, 4]) torch.Size([16, 4, 2])" in printed
    assert "(240, 1, 4)" in printed


def test_every_number_of_the_observation_is_explained() -> None:
    explained = set(re.findall(r"`([a-z0-9_]+)`", GUIDE))

    assert [name for name in Features(ObservationSettings(), ("car", "appliance")).names if name not in explained] == []


@pytest.mark.parametrize("change", ["forecast: false", "community: false", "history: true", "normalize: false"])
def test_the_table_of_variants_counts_well(change: str) -> None:
    name, _, value = change.partition(": ")
    features = Features(ObservationSettings.from_raw({name: value == "true"}), ("car", "appliance"))

    (row,) = [line for line in GUIDE.splitlines() if line.startswith(f"| `{change}`")]
    assert row.split("|")[-2].strip() == str(len(features.names))
