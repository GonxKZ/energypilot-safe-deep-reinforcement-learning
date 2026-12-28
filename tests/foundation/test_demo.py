"""The demo has to work on any machine: no repository, no network, no graphics card and nothing to prepare."""

import subprocess
import sys
from pathlib import Path

import pytest

from energypilot.commands.demo import usual
from energypilot.commands.evaluate import Evaluation
from energypilot.config import load
from tests.conftest import Order

ROOT = Path(__file__).parents[2]

# Whoever opens a connection finds out. Loading the module is harmless, and other libraries do it.
ALONE = """
import socket, sys

def refuse(*_, **__):
    raise AssertionError("the demo opened a connection")

for name in ("socket", "create_connection", "getaddrinfo", "socketpair"):
    setattr(socket, name, refuse)

from energypilot.cli import main

sys.argv = ["energypilot", "demo"]
try:
    main()
finally:
    print("loaded:", *sorted({name.partition(".")[0] for name in sys.modules}), file=sys.stderr)
"""


def demo_alone(folder: Path) -> tuple[str, set[str]]:
    """What the demo writes in an empty folder, without a single environment variable, and the libraries it loads."""
    done = subprocess.run(
        [sys.executable, "-c", ALONE], cwd=folder, env={}, capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 0, done.stderr
    assert "loaded:" in done.stderr
    return done.stdout, set(done.stderr.partition("loaded:")[2].split())


def test_it_needs_nothing_and_always_says_the_same(tmp_path: Path) -> None:
    told, loaded = demo_alone(tmp_path)
    again, _ = demo_alone(tmp_path)

    assert told == again
    assert "idle" in told
    assert "self-consumption" in told
    assert list(tmp_path.iterdir()) == []
    assert not {"torch", "citylearn", "gymnasium", "pvlib"} & loaded


def test_its_file_and_its_code_say_the_same() -> None:
    assert load(ROOT / "configs" / "demo.yaml", Evaluation) == usual()


def test_it_can_play_another_configuration(order: Order, tmp_path: Path) -> None:
    path = tmp_path / "small.yaml"
    path.write_text("""
scenario: { name: synthetic, settings: { scenarios: 1, homes: 2, days: 1 } }
forecaster: { name: persistence }
controllers: [{ name: idle }]
safety: { name: boxes }
""")

    code, told, _ = order("demo", "--config", str(path))

    assert code == 0
    assert "1 scenario of 1 day, 2 homes each" in told


@pytest.mark.parametrize("saved", [True, False])
def test_it_only_writes_where_it_is_told(order: Order, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: bool) -> None:
    monkeypatch.chdir(tmp_path)

    order("demo", *(["--output", "mine"] if saved else []))

    assert [path.name for path in tmp_path.iterdir()] == (["mine"] if saved else [])
