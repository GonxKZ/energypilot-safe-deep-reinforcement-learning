"""What the workflows of GitHub promise and nobody would notice until it was too late."""

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).parents[2] / ".github" / "workflows"


@pytest.mark.parametrize(
    ("event", "ref", "published"),
    [
        pytest.param("push", "tag", True, id="a tag that somebody pushes"),
        pytest.param("workflow_dispatch", "tag", False, id="a rehearsal on a tag"),
        pytest.param("workflow_dispatch", "branch", False, id="a rehearsal on a branch"),
        pytest.param("pull_request", "branch", False, id="a pull request"),
    ],
)
def test_only_a_tag_that_somebody_pushes_is_published(event: str, ref: str, published: bool) -> None:
    jobs = yaml.safe_load((WORKFLOWS / "release.yml").read_text())["jobs"]
    values = {"github.event_name": f"'{event}'", "github.ref_type": f"'{ref}'"}

    asked = [part.split(" == ") for part in jobs["publish"]["if"].split(" && ")]

    assert all(values[name] == wanted for name, wanted in asked) is published
