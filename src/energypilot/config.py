"""Configuration files: YAML, checked before anything runs, with a message that says which key is wrong."""

import os
import re
import reprlib
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import AfterValidator, ValidationError
from pydantic_core import ErrorDetails, InitErrorDetails, PydanticCustomError, PydanticSerializationError

from energypilot.registry import Choice, Settings

MOST_VALUES, MOST_LEVELS = 100_000, 100  # in a file; far more than anybody writes


class ConfigError(Exception):
    """A configuration that cannot be used. Every line of the message names the file and the key."""


class _Reader(yaml.SafeLoader):
    """Like every ``SafeLoader``, it only makes plain values. It also tells where the ones that cannot be are.

    And it reads 3e-4 and -.5 as the numbers they are. YAML 1.1, the version of PyYAML, takes them for texts.
    """

    def construct_object(self, node: yaml.Node, deep: bool = False) -> Any:
        usual: Any = super()  # PyYAML does not say its types
        try:
            return usual.construct_object(node, deep)
        except (yaml.YAMLError, RecursionError):
            raise
        except Exception as error:  # with !!bool maybe or the 30th of February, PyYAML lets out whatever went wrong inside
            what = reprlib.repr(node.value) if isinstance(node, yaml.ScalarNode) else "this"
            problem = f"{what} is not a valid {node.tag.rpartition(':')[2]}"
            raise yaml.constructor.ConstructorError(None, None, problem, node.start_mark) from error


_MORE_NUMBERS = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$|[-+]\.\d+$")
cast("Any", _Reader).add_implicit_resolver("tag:yaml.org,2002:float", _MORE_NUMBERS, list("-+.0123456789"))


def data_folder() -> Path:
    """Where the downloaded files are."""
    return Path(os.environ.get("ENERGYPILOT_DATA") or "data")


def runs_folder() -> Path:
    """Where every run leaves its folder."""
    return Path(os.environ.get("ENERGYPILOT_RUNS") or "runs")


def offered_by(package: str) -> AfterValidator:
    """Mark a field that holds a ``Choice``: ``package`` has to offer it, and it comes out with all its settings."""
    return AfterValidator(partial(_complete, package))


def load[S: Settings](path: Path, shape: type[S]) -> S:
    return _checked(path, shape.from_raw)


def load_choice(path: Path, package: str) -> Choice:
    """A file that holds a single component of ``package``, like those of ``configs/controllers/``."""
    return _checked(path, lambda raw: _complete(package, Choice.from_raw(raw)))


def _checked[T](path: Path, validate: Callable[[Any], T]) -> T:
    raw = _read(path)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: a file of settings has to be a mapping of keys and values")
    try:
        return validate(raw)
    except ValidationError as error:
        raise ConfigError("\n".join(f"{path}: {_told(one)}" for one in error.errors())) from error
    except PydanticSerializationError as error:  # !!binary, or half a character
        raise ConfigError(f"{path}: it has a text with characters that do not exist") from error


def _read(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"{path}: {error.strerror}") from error
    except UnicodeDecodeError as error:
        raise ConfigError(f"{path}: {error}") from error
    try:
        reader: Any = _Reader(text)
        root: yaml.Node | None = reader.get_single_node()
        if root is None:
            return None
        _look_over(path, root)
        return reader.construct_document(root)
    except yaml.MarkedYAMLError as error:
        raise ConfigError(f"{path}{_place(error.problem_mark)}: {error.problem}") from error
    except RecursionError:
        raise ConfigError(f"{path}: its values are nested too deep") from None
    except (yaml.YAMLError, ValueError, OverflowError) as error:  # the last two, for a character that does not exist
        raise ConfigError(f"{path}: {' '.join(str(error).split())}") from error


def _look_over(path: Path, root: yaml.Node) -> None:
    """Refuse what YAML takes without a word: a key written twice, endless nesting and aliases that multiply their values."""
    waiting, seen = [(root, 1)], 0
    while waiting:
        node, level = waiting.pop()
        seen += 1
        if level > MOST_LEVELS:
            raise ConfigError(f"{path}: its values are nested too deep")
        if seen > MOST_VALUES:
            raise ConfigError(f"{path}: it has too many values, counting every use of its aliases")
        if isinstance(node, yaml.SequenceNode):
            waiting += [(part, level + 1) for part in node.value]
        if isinstance(node, yaml.MappingNode):
            waiting += [(part, level + 1) for pair in node.value for part in pair]
            written: set[str] = set()
            for key in (key for key, _ in node.value if isinstance(key, yaml.ScalarNode)):
                if key.value in written:
                    raise ConfigError(f"{path}{_place(key.start_mark)}: the key {key.value!r} is written twice")
                written.add(key.value)


def _place(mark: Any) -> str:
    return f":{mark.line + 1}:{mark.column + 1}" if mark else ""


def _told(error: ErrorDetails) -> str:
    parts = [f"[{part}]" if isinstance(part, int) else "." + part.replace("\n", r"\n") for part in error["loc"]]
    key = "".join(parts).removeprefix(".")
    reason = "unknown key" if error["type"] == "extra_forbidden" else error["msg"].removeprefix("Value error, ")
    return f"{key}: {reason}" if key else reason


def _complete(package: str, choice: Choice) -> Choice:
    try:
        component = choice.component(package)
    except ValueError as error:
        raise _wrong(choice, [(("name",), "unknown_component", str(error), choice.name)]) from None
    try:
        settings = component.settings.from_raw(choice.settings)
    except ValidationError as error:
        found = [(("settings", *one["loc"]), one["type"], one["msg"], one["input"]) for one in error.errors()]
        raise _wrong(choice, found) from None
    return Choice(name=choice.name, settings=settings.model_dump(mode="json"))


def _wrong(choice: Choice, errors: list[tuple[tuple[int | str, ...], Any, str, Any]]) -> ValidationError:
    """An error of pydantic with the path inside ``choice``, so that whoever contains it puts its own path before."""
    details = [
        InitErrorDetails(type=PydanticCustomError(kind, "{reason}", {"reason": reason}), loc=loc, input=value)
        for loc, kind, reason, value in errors
    ]
    return ValidationError.from_exception_data(choice.name, details)
