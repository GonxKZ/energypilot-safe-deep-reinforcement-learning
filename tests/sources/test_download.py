"""What a source does with its files: bring them, check them and never leave a wrong one behind."""

import hashlib
from pathlib import Path

import pytest

from energypilot.registry import MissingData
from energypilot.sources.base import DamagedData, Download, SourceFile
from tests.sources.conftest import Publish
from tests.sources.server import Answer, Shelf

HOMES, SUN = b"home;kwh\n1;3,5\n", b"hour;sun\n12;0,8\n"
SHA = hashlib.sha256(HOMES).hexdigest()


def source(*files: SourceFile) -> Download:
    return Download(name="homes", files=files, license="CC0 1.0 (https://example.org/licence)", citation="Somebody (2026)")


def test_every_file_is_brought_to_its_place(publish: Publish, tmp_path: Path) -> None:
    both = source(publish("homes.csv", HOMES), publish("weather/sun.csv", SUN))

    both.fetch(tmp_path / "new")

    assert (tmp_path / "new" / "homes.csv").read_bytes() == HOMES
    assert (tmp_path / "new" / "weather" / "sun.csv").read_bytes() == SUN
    assert both.verify(tmp_path / "new") == []


def test_what_is_already_there_is_not_asked_for_again(publish: Publish, web: Shelf, tmp_path: Path) -> None:
    both = source(publish("homes.csv", HOMES), publish("sun.csv", SUN))
    (tmp_path / "homes.csv").write_bytes(HOMES)

    both.fetch(tmp_path)

    assert web.paths() == ["/sun.csv"]


def test_a_file_that_somebody_changed_is_told_and_brought_again(publish: Publish, tmp_path: Path) -> None:
    both = source(publish("homes.csv", HOMES), publish("sun.csv", SUN))
    both.fetch(tmp_path)
    (tmp_path / "homes.csv").write_bytes(HOMES.replace(b"3,5", b"3,6"))
    (tmp_path / "sun.csv").unlink()

    changed, missing = both.verify(tmp_path)

    assert changed.startswith(f"{tmp_path / 'homes.csv'} is not the file that was published: its SHA-256 is ")
    assert changed.endswith(f" and has to be {SHA}")
    assert missing == f"{tmp_path / 'sun.csv'} is missing"
    both.fetch(tmp_path)
    assert both.verify(tmp_path) == []


def test_nothing_about_the_user_is_sent(publish: Publish, web: Shelf, tmp_path: Path) -> None:
    source(publish("homes.csv", HOMES)).fetch(tmp_path)

    ((_, headers),) = web.asked
    assert set(headers) == {"Accept-Encoding", "Connection", "Host", "User-Agent"}
    assert headers["User-Agent"].startswith("Python-urllib/")


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        pytest.param(Answer(HOMES.replace(b"3,5", b"9,5")), "its SHA-256 is ", id="other content of the same size"),
        pytest.param(Answer(HOMES + b"2;9,9\n"), f"has more than the {len(HOMES)} bytes", id="longer"),
        pytest.param(Answer(HOMES[:-4]), f"ended after {len(HOMES) - 4} of {len(HOMES)} bytes", id="shorter"),
        pytest.param(Answer(HOMES[:-4], headers={"Content-Length": str(len(HOMES))}), "ended after", id="cut on the way"),
        pytest.param(Answer(status=404), "HTTP Error 404", id="gone"),
        pytest.param(Answer(status=302, headers={"Location": "ftp://127.0.0.1/homes.csv"}), "sends to ftp:", id="to ftp"),
        pytest.param(
            Answer(status=302, headers={"Location": "file:///etc/passwd"}), "'file:///etc/passwd' is not allowed", id="to a file"
        ),
        pytest.param(Answer(status=302, headers={"Location": "/homes.csv"}), "redirect", id="round and round"),
    ],
)
def test_a_bad_download_stops_with_its_address_and_leaves_nothing(
    publish: Publish, web: Shelf, tmp_path: Path, answer: Answer, reason: str
) -> None:
    file = publish("homes.csv", HOMES, answer)

    with pytest.raises(DamagedData, match=reason) as stopped:
        source(file).fetch(tmp_path)

    assert file.url in str(stopped.value)
    assert list(tmp_path.iterdir()) == []


def test_a_bad_download_does_not_touch_the_file_that_was_there(publish: Publish, tmp_path: Path) -> None:
    file = publish("homes.csv", HOMES, Answer(b"<html>We will be back soon</html>"))
    (tmp_path / "homes.csv").write_bytes(b"an older edition")

    with pytest.raises(DamagedData, match="has more than"):
        source(file).fetch(tmp_path)

    assert (tmp_path / "homes.csv").read_bytes() == b"an older edition"


@pytest.mark.parametrize("busy", [Answer(status=429), Answer(status=503), Answer(HOMES[:3])], ids=["429", "503", "cut"])
def test_what_may_pass_is_tried_again_after_a_while(publish: Publish, web: Shelf, tmp_path: Path, busy: Answer) -> None:
    source(publish("homes.csv", HOMES, busy, busy, Answer(HOMES))).fetch(tmp_path)

    assert web.paths() == ["/homes.csv"] * 3
    assert web.waits == [1.0, 4.0]


@pytest.mark.parametrize("answer", [Answer(status=404), Answer(HOMES.replace(b"3,5", b"9,5"))], ids=["gone", "other content"])
def test_what_will_not_pass_is_asked_for_once(publish: Publish, web: Shelf, tmp_path: Path, answer: Answer) -> None:
    with pytest.raises(DamagedData):
        source(publish("homes.csv", HOMES, answer)).fetch(tmp_path)

    assert (len(web.asked), web.waits) == (1, [])


def test_a_server_that_is_always_busy_is_left_alone(publish: Publish, web: Shelf, tmp_path: Path) -> None:
    with pytest.raises(DamagedData, match="HTTP Error 503"):
        source(publish("homes.csv", HOMES, Answer(status=503))).fetch(tmp_path)

    assert len(web.asked) == 3


def test_a_server_that_does_not_answer_is_told_by_its_address(web: Shelf, tmp_path: Path) -> None:
    gone = SourceFile(path="homes.csv", url="http://127.0.0.1:1/homes.csv", size=3, sha256=SHA)

    with pytest.raises(DamagedData, match=r"^http://127\.0\.0\.1:1/homes\.csv: .*refused"):
        source(gone).fetch(tmp_path)


def test_a_folder_that_cannot_be_written_is_not_the_fault_of_the_network(publish: Publish, web: Shelf, tmp_path: Path) -> None:
    file = publish("homes.csv", HOMES)
    (tmp_path / "homes.csv.part").mkdir()

    with pytest.raises(IsADirectoryError, match=r"homes\.csv\.part"):
        source(file).fetch(tmp_path)

    assert web.waits == []


def test_whoever_reads_gets_what_was_checked(publish: Publish, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    homes, place = source(publish("homes.csv", HOMES)), tmp_path / "homes" / "homes.csv"
    monkeypatch.setenv("ENERGYPILOT_DATA", str(tmp_path))

    with pytest.raises(MissingData, match=rf"^{place} is missing: run energypilot data fetch homes$"):
        homes.read("homes.csv")
    homes.fetch(tmp_path / "homes")
    assert homes.read("homes.csv") == HOMES
    place.write_bytes(HOMES.replace(b"3,5", b"3,6"))
    with pytest.raises(DamagedData, match=rf"^{place} is not the file .* has to be {SHA}: run energypilot data fetch homes$"):
        homes.read("homes.csv")


@pytest.mark.parametrize(
    "path", ["", ".", "..", "../homes.csv", "a/../../homes.csv", "/etc/homes.csv", "a\\homes.csv", "C:/homes.csv"]
)
def test_a_file_cannot_leave_the_folder_of_its_source(path: str) -> None:
    with pytest.raises(ValueError, match="cannot be the path of a file inside the folder of its source"):
        SourceFile(path=path, url="https://example.org/homes.csv", size=3, sha256=SHA)


@pytest.mark.parametrize(
    "url", ["http://example.org/homes.csv", "file:///etc/passwd", "ftp://example.org/homes.csv", "homes.csv"]
)
def test_an_address_has_to_be_safe(url: str) -> None:
    with pytest.raises(ValueError, match="does not begin with https://"):
        SourceFile(path="homes.csv", url=url, size=3, sha256=SHA)


@pytest.mark.parametrize("sha256", ["", "abc", SHA.upper(), "g" * 64])
def test_a_file_needs_its_sha_256(sha256: str) -> None:
    with pytest.raises(ValueError, match="is not a SHA-256"):
        SourceFile(path="homes.csv", url="https://example.org/homes.csv", size=3, sha256=sha256)
