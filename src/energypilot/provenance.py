"""Where a result comes from: the commit of the code, the libraries and the machine."""

import os
import platform
import re
import subprocess  # nosec B404 # only to ask git, in _git
from importlib import metadata
from pathlib import Path
from threading import Event, Thread
from types import TracebackType
from typing import Self

from pydantic import JsonValue

PACKAGE = Path(__file__).parent
CORES = Path("/sys/devices/system/cpu")
NVIDIA = Path("/proc/driver/nvidia/gpus")
STATUS = Path("/proc/self/status")


def source(package: Path = PACKAGE) -> dict[str, JsonValue]:
    """Commit of the repository that holds the code, and whether everything in it was committed.

    Both are null if the code was installed from a wheel, even inside the repository of another project.
    """
    if _git(package, "ls-files", "--error-unmatch", "__init__.py") is None:
        return {"commit": None, "clean": None}
    # Whoever tells git to hide the files it does not know would have a clean run with a control that nobody else has.
    changes = _git(package, "status", "--porcelain", "--untracked-files=normal")
    return {"commit": _git(package, "rev-parse", "HEAD"), "clean": changes == ""}


def _git(folder: Path, *arguments: str) -> str | None:
    try:
        # The arguments are written in this file and no shell reads them. Where git is depends on the machine.
        done = subprocess.run(["git", "-C", folder, *arguments], capture_output=True, text=True, check=True)  # nosec B603 B607
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def versions() -> dict[str, str]:
    """Python, this package and those it needs, as they are installed."""
    names = {re.split(r"[^\w.-]", requirement, maxsplit=1)[0] for requirement in metadata.requires("energypilot") or ()}
    found = {"python": platform.python_version()}
    for name in ["energypilot", *sorted(names)]:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:  # an extra that nobody asked for
            continue
    return found


def machine() -> dict[str, JsonValue]:
    """What the machine is made of. The graphics cards are read from the driver, so nobody has to load PyTorch."""
    cards = [_field(card, "Model") for card in sorted(NVIDIA.glob("*/information"))]
    processor = _field(Path("/proc/cpuinfo"), "model name") or platform.machine()
    return {"system": platform.platform(), "processor": processor, "cores": os.cpu_count(), "gpus": list(cards)}


def _field(file: Path, name: str) -> str:
    """The first value of ``name`` in a file with one ``name: value`` in each line."""
    try:
        found = re.search(rf"^{name}\s*:\s*(.*?)\s*$", file.read_text(), re.MULTILINE)
    except OSError:
        return ""
    return found[1] if found else ""


def memory_mb() -> int | None:
    """The most that this process has had at once, or None if the system does not tell.

    ``getrusage`` is no use: Linux gives a new process the highest mark of whoever started it.
    """
    most = _field(STATUS, "VmHWM")  # as "123456 kB"
    return int(most.split()[0]) // 1024 if most else None


def frequency_ghz() -> float | None:
    """Present frequency of the core that runs the main thread, or None if the system does not tell."""
    try:
        core = Path("/proc/self/stat").read_text().rpartition(")")[2].split()[36]  # field 39, "processor", of proc(5)
        return int((CORES / f"cpu{core}" / "cpufreq" / "scaling_cur_freq").read_text()) / 1e6
    except OSError:
        return None


class Pace:
    """Mean frequency of the processor while the block runs. Without it, a time measured on a laptop says little."""

    def __init__(self, every_s: float = 1.0) -> None:
        self._every_s = every_s
        self._total, self._readings = 0.0, 0
        self._over = Event()
        self._thread = Thread(target=self._watch, daemon=True)

    @property
    def mean_ghz(self) -> float | None:
        return self._total / self._readings if self._readings else None

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        self._over.set()
        self._thread.join()

    def _watch(self) -> None:
        while (reading := frequency_ghz()) is not None:
            self._total += reading
            self._readings += 1
            if self._over.wait(self._every_s):
                return
