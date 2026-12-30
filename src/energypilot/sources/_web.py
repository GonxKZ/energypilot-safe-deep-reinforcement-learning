"""The only place of the program that asks the network for anything."""

from http.client import HTTPException, HTTPMessage
from time import sleep
from typing import IO
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from energypilot.sources import base
from energypilot.sources.base import DamagedData, SourceFile

WAITS = (1.0, 4.0)  # seconds before asking again
PATIENCE = 60.0  # seconds without an answer


class _SafeRedirects(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str
    ) -> Request | None:
        if not newurl.startswith(base.SAFE):
            raise HTTPError(req.full_url, code, f"it sends to {newurl}, which does not begin with {base.SAFE}", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def get(file: SourceFile) -> bytes:
    """What there is at the address of ``file``, if it has its size. Whatever may pass, such as a cut, gets three attempts."""
    waits = iter(WAITS)
    while True:
        try:
            content = _asked(file)
            break
        except (OSError, HTTPException) as error:
            wait = next(waits, None) if _may_pass(error) else None
            if wait is None:
                raise DamagedData(f"{file.url}: {error}") from error
        sleep(wait)
    if len(content) > file.size:
        raise DamagedData(f"{file.url} has more than the {file.size} bytes of the file that was published")
    return content


def _asked(file: SourceFile) -> bytes:
    try:
        with build_opener(_SafeRedirects).open(file.url, timeout=PATIENCE) as answer:
            content: bytes = answer.read(file.size + 1)  # whatever a server sends, no more than this gets into memory
    except HTTPError as error:
        error.close()  # it is also the answer, and keeps the connection open
        raise
    if len(content) < file.size:
        raise ConnectionError(f"it ended after {len(content)} of {file.size} bytes")
    return content


def _may_pass(error: Exception) -> bool:
    return not isinstance(error, HTTPError) or error.code == 429 or error.code >= 500
