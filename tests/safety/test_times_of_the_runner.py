"""It fails on purpose, to read in the log how long a row takes in the runner. The next commit takes it away."""

import os
import subprocess
import sys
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
    counts[:] = [0]
    asked, limits = drawn(homes, units, 1000)
    project(asked, limits, deadline=False)
    steps = np.array(counts[1:])
    print(homes, units, "searches", steps.size, "steps: mean %.2f, 99 %% %d, most %d" % (steps.mean(), np.percentile(steps, 99), steps.max()))
"""

ACCURACY = """
import numpy as np
from energypilot.safety.projection import project
from tests.safety.test_optimality import SHAPES, distance_from_optimal, drawn, solved
for homes, units, cases in SHAPES:
    asked, limits = drawn(homes, units, cases)
    power, excess = project(asked, limits, deadline=False)
    print(f"{homes:3d} homes {units} units {cases} cases: from optimal {distance_from_optimal(asked, power, limits).max():.2e} kW,",
          f"from OSQP {np.abs(power - solved(asked, limits)).max():.2e} kW, moved {np.mean(np.abs(power - asked).max((1, 2)) > 0):.1%}")
"""

PROFILE = """
import cProfile, pstats
import numpy as np
from energypilot.contracts.safety import SafetyCase
from energypilot.registry import Choice
from energypilot.simulation.episode import play_row
from tests.safety.measure_times import EVERY_SIGNAL, everything, placed
for share in (0.0, 1.0):
    simulator = placed(480)
    view, limits = simulator.view(), simulator.limits()
    order = everything(view, share)
    asked = simulator.request(order)
    case = SafetyCase(view=view, order=order, requested_kw=asked, fallback_kw=asked, limits=limits)
    shield = Choice(name="shield", settings=EVERY_SIGNAL).make("energypilot.safety")
    shield.reset(np.arange(480))
    record = play_row(placed(480), view, order, shield)
    shield.rule(case)
    shield.observe(record)
    print("share", share, "rows with residual", (record.ruling.residual_kw > 1e-3).sum())
    profile = cProfile.Profile()
    profile.enable()
    for _ in range(300):
        shield.rule(case)
        shield.observe(record)
    profile.disable()
    pstats.Stats(profile).sort_stats("cumulative").print_stats(28)
"""


def test_the_times_of_the_runner() -> None:
    said = [next(line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))]
    for words, jit in [
        (["-m", "tests.safety.measure_times"], "0"),
        (["-m", "tests.safety.measure_times"], "0"),
        (["-m", "tests.safety.measure_times"], "0"),
        (["-c", ACCURACY], "0"),
        (["-c", STEPS], "1"),
        (["-c", PROFILE], "0"),
    ]:
        done = subprocess.run(
            [sys.executable, *words], capture_output=True, text=True, check=False, env=os.environ | {"NUMBA_DISABLE_JIT": jit}
        )
        said.append(done.stdout + done.stderr[-2000:])
    pytest.fail("\n".join(said))
