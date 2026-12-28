"""Settings and fixtures shared by every test."""

import importlib
import importlib.util
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from hypothesis import settings

# The first example compiles the physics, which takes seconds. In CI, Hypothesis already works without this limit.
settings.register_profile("default", settings.get_profile("default"), deadline=None)

type Offer = Callable[[str, str, str], None]


@pytest.fixture
def offer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Offer]:
    """Add a file to a folder of ``energypilot`` for one test: ``offer("controllers", "my_rule.py", code)``.

    The folder may be one that nobody has written yet. Everything is forgotten when the test ends.
    """
    before, shelf = set(sys.modules), tmp_path / "offered"

    def add(folder: str, file: str, code: str) -> None:
        place, package = shelf / folder, f"energypilot.{folder}"
        place.mkdir(parents=True, exist_ok=True)
        (place / file).write_text(code)
        if importlib.util.find_spec(package) is None:
            (place / "__init__.py").touch()
            _extend(monkeypatch, "energypilot", shelf)
        else:
            _extend(monkeypatch, package, place)
        importlib.invalidate_caches()

    yield add
    for name in set(sys.modules) - before:
        module, parent = sys.modules[name], sys.modules.get(name.rpartition(".")[0])
        if (getattr(module, "__file__", None) or "").startswith(str(shelf)):
            del sys.modules[name]
            if parent is not None and hasattr(parent, name.rpartition(".")[2]):
                delattr(parent, name.rpartition(".")[2])


def _extend(monkeypatch: pytest.MonkeyPatch, package: str, folder: Path) -> None:
    path = list(importlib.import_module(package).__path__)
    if str(folder) not in path:
        monkeypatch.setattr(f"{package}.__path__", [*path, str(folder)])
