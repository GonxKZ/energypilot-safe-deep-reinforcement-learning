"""It fails on purpose, to read in the log what the runner says. The next commit takes it away."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

STEPS = """
import numpy as np
from energypilot.safety import _nearest
from energypilot.safety.projection import project
from tests.safety.test_optimality import SHAPES, drawn
counts, inside = [], [False]
total, search = _nearest._total, _nearest._search
def counted_total(*args):
    counts[-1] += inside[0]
    return total(*args)
def counted_search(*args):
    counts.append(0)
    inside[0] = True
    try:
        return search(*args)
    finally:
        inside[0] = False
_nearest._total, _nearest._search = counted_total, counted_search
for homes, units, _ in SHAPES:
    for full in (False, True):
        counts[:] = [0]
        asked, limits = drawn(homes, units, 1000)
        project(limits.unit_high_kw if full else asked, limits, deadline=False)
        steps = np.array(counts[1:])
        print(homes, units, full, steps.size, "steps: mean %.2f, 99 %% %d, most %d" % (steps.mean(), np.percentile(steps, 99), steps.max()))
"""


def test_the_times_of_the_runner() -> None:
    time.sleep(60)  # until the other tests are over
    said = [next(line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))]
    env = {name: value for name, value in os.environ.items() if not name.startswith("PYTEST")}
    for words, jit in (
        (["-m", "tests.safety.measure_times"], "0"),
        (["-m", "tests.safety.measure_times"], "0"),
        (["-c", STEPS], "1"),
        (["tests/safety/mutants_once.py", "0/1"], "0"),
    ):
        done = subprocess.run(
            [sys.executable, *words],
            capture_output=True,
            text=True,
            check=False,
            env=env | {"NUMBA_DISABLE_JIT": jit},
            timeout=400,
        )
        said.append(done.stdout + done.stderr[-2000:])
    pytest.fail("\n".join(said))
