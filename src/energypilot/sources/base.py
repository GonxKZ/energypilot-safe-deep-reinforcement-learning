"""What every source shares: the files that it declares, how they are brought and how anybody knows that they are the same."""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from operator import methodcaller
from pathlib import Path
from typing import Protocol

from energypilot.config import data_folder
from energypilot.registry import MissingData
from energypilot.runs import write_whole

SAFE = "https://"  # how every address begins, also those to which a server sends


class DamagedData(OSError):
    """A file that could not be brought, or that is not the one that was published."""


@dataclass(frozen=True, slots=True, kw_only=True)
class SourceFile:
    """A file as it was published. Its SHA-256 says which edition was used."""

    path: str  # relative to the folder of the source, with / between its parts
    url: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"\w[\w.-]*(/\w[\w.-]*)*", self.path, re.ASCII):
            raise ValueError(f"{self.path!r} cannot be the path of a file inside the folder of its source")
        if not self.url.startswith(SAFE):
            raise ValueError(f"the address of {self.path}, {self.url!r}, does not begin with {SAFE}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError(f"{self.sha256!r}, of {self.path}, is not a SHA-256")


class Source(Protocol):
    """Files that somebody else published. The repository says where they are and never holds them."""

    @property
    def files(self) -> Sequence[SourceFile]: ...

    @property
    def license(self) -> str: ...  # name and address of the text that was checked

    @property
    def citation(self) -> str: ...

    def fetch(self, folder: Path) -> None: ...

    def verify(self, folder: Path) -> Sequence[str]: ...  # one message per file that is missing or differs


@dataclass(frozen=True, slots=True, kw_only=True)
class Download:
    """A source whose files are brought one by one, each from its address."""

    name: str  # that of its component, and of its folder
    files: tuple[SourceFile, ...]
    license: str
    citation: str

    def fetch(self, folder: Path) -> None:
        """Bring what is missing or differs. No file gets its name until its SHA-256 is right."""
        from energypilot.sources import _web  # nothing else needs the network, and it takes a while to load

        for file in self.files:
            place = folder / file.path
            if _fault(place, file) is None:
                continue
            content = _web.get(file)
            if fault := _difference(content, file):
                raise DamagedData(f"{file.url} {fault}")
            place.parent.mkdir(parents=True, exist_ok=True)
            write_whole(place, methodcaller("write_bytes", content))

    def verify(self, folder: Path) -> Sequence[str]:
        return [fault for file in self.files if (fault := _fault(folder / file.path, file))]

    def read(self, path: str) -> bytes:
        """One of its files, from the folder of the data. What is checked is what is given, so nobody can change it in between."""
        file = next(file for file in self.files if file.path == path)
        place, remedy = data_folder() / self.name / path, f"run energypilot data fetch {self.name}"
        try:
            content = place.read_bytes()
        except FileNotFoundError:
            raise MissingData(f"{place} is missing: {remedy}") from None
        if fault := _difference(content, file):
            raise DamagedData(f"{place} {fault}: {remedy}")
        return content


def listed(name: str, address: str) -> tuple[SourceFile, ...]:
    """The files of a list of this folder, which has the path, the size and the SHA-256 of each. All are below ``address``."""
    rows = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    return tuple(SourceFile(path=path, url=f"{address}/{path}", size=size, sha256=sha256) for path, size, sha256 in rows)


def _fault(place: Path, file: SourceFile) -> str | None:
    try:
        fault = _difference(place.read_bytes(), file)
    except FileNotFoundError:
        fault = "is missing"
    return fault and f"{place} {fault}"


def _difference(content: bytes, file: SourceFile) -> str | None:
    found = hashlib.sha256(content).hexdigest()
    if found == file.sha256:
        return None
    return f"is not the file that was published: its SHA-256 is {found} and has to be {file.sha256}"
