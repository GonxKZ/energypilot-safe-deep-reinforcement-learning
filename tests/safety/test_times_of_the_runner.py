"""It fails on purpose, to read in the log what the runner says. The next commit takes it away."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest


def test_the_times_of_the_runner() -> None:
    time.sleep(60)  # until the other tests are over
    said = [next(line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))]
    env = {name: value for name, value in os.environ.items() if not name.startswith("PYTEST")}
    for words in (
        ["-m", "tests.safety.measure_times"],
        ["-m", "tests.safety.measure_times"],
        ["tests/safety/mutants_once.py", "0/1"],
    ):
        done = subprocess.run([sys.executable, *words], capture_output=True, text=True, check=False, env=env, timeout=400)
        said.append(done.stdout + done.stderr[-2000:])
    pytest.fail("\n".join(said))
