"""What the tests of the sources share."""

import hashlib
from collections.abc import Callable, Iterator

import pytest

from energypilot.sources import base
from energypilot.sources.base import SourceFile
from tests.sources.server import Answer, Shelf, shelf

type Publish = Callable[..., SourceFile]


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> Iterator[Shelf]:
    """A server that sources may read although it has no certificate."""
    with shelf() as server:
        monkeypatch.setattr(base, "SAFE", "http://127.0.0.1:")
        monkeypatch.setattr("energypilot.sources._web.sleep", server.waits.append)
        yield server


@pytest.fixture
def publish(web: Shelf) -> Publish:
    """Put a file on the server and get how a source would declare it: ``publish("homes.csv", b"...")``."""

    def put(path: str, body: bytes, *answers: Answer) -> SourceFile:
        web.answers[f"/{path}"] = list(answers) or [Answer(body)]
        return SourceFile(path=path, url=f"{web.address}/{path}", size=len(body), sha256=hashlib.sha256(body).hexdigest())

    return put
