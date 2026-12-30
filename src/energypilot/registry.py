"""Components found by reading a package, so that adding one never edits a shared file.

A module that offers something declares ``COMPONENT = Component("name", SettingsClass, factory)``. Nothing else is
needed: the command line, the experiment files and the tests see it as soon as the file exists. A module that offers a
family of small things, like the indicators of ``metrics``, declares ``COMPONENTS``, a tuple of them.
"""

import importlib
import importlib.util
import pkgutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Self, cast

from pydantic import BaseModel, ConfigDict, JsonValue
from pydantic_core import to_json

FOLDERS = (
    "scenarios",
    "forecasting",
    "controllers",
    "oracles",
    "safety",
    "agents",
    "metrics",
    "estimation",
    "sources",
    "studies",
)


class MissingData(Exception):
    """A component needs files that are not on this machine. The message names them and the command that brings them."""


class ComponentError(Exception):
    """Two files offer the same component, or one of them is not called like what it offers."""


class Settings(BaseModel):
    """Base of every configuration: an unknown key is an error, numbers are finite and nothing changes after validation.

    Every value has to be of its type already: neither ``true`` nor ``"7"`` is a number, and 1 is not ``true``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)

    @classmethod
    def from_raw(cls, raw: object) -> Self:
        """What a file says, where there are no tuples, paths or dates. They are made from lists and texts, as in strict JSON."""
        return cls.model_validate_json(to_json(raw))


@dataclass(frozen=True, slots=True)
class Component[P: Settings, T]:
    name: str
    settings: type[P]
    build: Callable[[P], T]

    def make(self, raw: Mapping[str, JsonValue]) -> T:
        return self.build(self.settings.from_raw(raw))


def discover(package: str) -> dict[str, Component[Settings, Any]]:
    """Import every public module of ``package`` and index what it offers by name. A package nobody wrote offers none."""
    if importlib.util.find_spec(package) is None:
        return {}
    found: dict[str, Component[Settings, Any]] = {}
    files: dict[str, str] = {}
    alone: list[str] = []
    for module in pkgutil.iter_modules(importlib.import_module(package).__path__):
        if module.name.startswith("_"):
            continue
        loaded = importlib.import_module(f"{package}.{module.name}")
        one = cast("Component[Settings, Any] | None", getattr(loaded, "COMPONENT", None))
        family = cast("tuple[Component[Settings, Any], ...]", getattr(loaded, "COMPONENTS", ()))
        for component in (*([one] if one else []), *family):
            if component.name in found:
                both = f"{files[component.name]} and {module.name}.py"
                raise ComponentError(f"two components of {package} are called {component.name!r}: {both}")
            found[component.name] = component
            files[component.name] = f"{module.name}.py"
        alone += [one.name] if one else []
    for name in alone:
        expected = f"{name.replace('-', '_')}.py"
        if files[name] != expected:
            raise ComponentError(f"the component {name!r} of {package} is in {files[name]} and has to be in {expected}")
    return found


def catalog() -> dict[str, dict[str, Component[Settings, Any]]]:
    """Every component there is, by folder. Those that nobody has written yet are empty."""
    return {folder: discover(f"energypilot.{folder}") for folder in FOLDERS}


class Choice(Settings):
    """A component named in a configuration file."""

    model_config = ConfigDict(allow_inf_nan=True)  # the settings of the component refuse them, and say which one it is

    name: str
    settings: dict[str, JsonValue] = {}

    def component(self, package: str) -> Component[Settings, Any]:
        """The component itself. ``package`` is the folder that offers it, such as "energypilot.controllers"."""
        found = discover(package)
        if self.name not in found:
            raise ValueError(f"{package} has no component called {self.name!r}; it has {', '.join(sorted(found)) or 'none'}")
        return found[self.name]

    def make(self, package: str) -> Any:
        """What the component builds with these settings."""
        return self.component(package).make(self.settings)
