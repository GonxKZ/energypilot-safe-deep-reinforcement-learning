"""Break the code in one place at a time and see whether some test notices. Usage: mutants.py <part>/<parts> [file...]"""

import importlib.abc
import importlib.util
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import pytest
from hypothesis import Phase, settings

ROOT = Path(__file__).resolve().parents[2]
SAFETY = ROOT / "src/energypilot/safety"

FAST = ["tests/safety/test_shield.py", "tests/safety/test_monitoring.py"]
MUTANTS = {
    # file: (old, new, tests)
    "shield.py": [
        ("away > self._settings.most_distance_kw", "away >= self._settings.most_distance_kw", FAST),
        ("| ~case.order.trusted", "", FAST),
        ("(_strange(case.order) > 0) | ", "", FAST),
        ("(distrusted | self._overspent[: away.size])", "distrusted", FAST),
        ("spare[some], _only(limits, some)", "case.requested_kw[some], _only(limits, some)", FAST),
        ("distance_kw=distance_kw(power, case.requested_kw)", "distance_kw=away", FAST),
        ("power[some], excess[some] = project(", "power[some], _ = project(", FAST),
        ("deadline=self._settings.deadline, least_kw=least[some]", "deadline=False, least_kw=least[some]", FAST),
        ("deadline=self._settings.deadline, least_kw=least[some]", "deadline=self._settings.deadline", FAST),
        ("deadline=self._settings.deadline, least_kw=least)", "deadline=self._settings.deadline)", FAST),
        ("late_kw(power, limits)\n", "late_kw(case.requested_kw, limits)\n", FAST),
        ("if settings.deadline:", "if True:", FAST),
        ("rows += 1", "rows += 2", FAST),
        ("count[rows % day == 0] = 0", "pass", FAST),
        ("spent[gone == 1] = 0", "pass", FAST),
        ("over[gone == 1] = False", "pass", FAST),
        ("over |= self._log", "over = self._log", FAST),
        (".costs(record).mean(1)", ".costs(record).sum(1)", FAST),
        ("budget * gone + WATT_HOUR", "budget + WATT_HOUR", FAST),
        ("budget * gone + WATT_HOUR", "budget * gone - WATT_HOUR", FAST),
        ("((rows - 1) % week + 1)", "(rows % week)", FAST),
        ("self._away_kw > WATT", "self._away_kw > 0", FAST),
        ("where=nominal > 0).max(-1)", "where=nominal > 0).min(-1)", FAST),
        ("where=nominal > 0).max(-1)", "where=nominal > 0).sum(-1)", FAST),
        ("memory[copies] = 0", "memory[:] = 0", FAST),
        (
            "for memory in (self._rows, self._interventions, self._spent_kwh, self._overspent):",
            "for memory in (self._rows, self._spent_kwh, self._overspent):",
            FAST,
        ),
        (
            "for memory in (self._rows, self._interventions, self._spent_kwh, self._overspent):",
            "for memory in (self._interventions, self._spent_kwh, self._overspent):",
            FAST,
        ),
        (
            "for memory in (self._rows, self._interventions, self._spent_kwh, self._overspent):",
            "for memory in (self._rows, self._interventions, self._spent_kwh):",
            FAST,
        ),
        ("TIMES_THE_USUAL = 3", "TIMES_THE_USUAL = 4", FAST),
        ("MOST_DRIFT = 0.01", "MOST_DRIFT = 0.013", FAST),
        ("WATT_HOUR = 1e-3", "WATT_HOUR = 1.0", FAST),
        ("parts[name] = _only(part, copies)", "pass", FAST),
        ("count_nonzero(~np.isfinite(", "count_nonzero(np.isnan(", FAST),
        ("[order.battery_low_kw, order.battery_high_kw, devices]", "[order.battery_low_kw, order.battery_high_kw]", FAST),
    ],
    "_alarms.py": [
        ("WATT = 1e-3", "WATT = 1e-2", FAST),
        ("WATT = 1e-3", "WATT = 0.5e-3", FAST),
        ("over = flows.live & (value > threshold)", "over = value > threshold", FAST),
        ("over = flows.live & (value > threshold)", "over = flows.live & (value >= threshold)", FAST),
        ('begins = over if effect == "count" else over & ~lasting', "begins = over", FAST),
        ('begins = over if effect == "count" else over & ~lasting', "begins = over & ~lasting", FAST),
        ("            lasting[copies] = False\n", "            pass\n", FAST),
        ("            lasting[copies] = False\n", "            lasting[:] = False\n", FAST),
        ("        for n in copies:\n            self._alarms[n] = []\n", "", FAST),
        ("        del self._alarms[over.size :]", "        pass  # ", [*FAST, "tests/safety/test_projection_layer.py"]),
    ],
    "multipliers.py": [
        (".clamp(0.0, gains.most_accumulated)", ".clamp(max=gains.most_accumulated)", ["tests/safety/test_multipliers.py"]),
        (".clamp(0.0, gains.most_accumulated)", ".clamp(min=0.0)", ["tests/safety/test_multipliers.py"]),
        ("return price.clamp(min=0.0)", "return price", ["tests/safety/test_multipliers.py"]),
        ("rise = (excess - self._excess).clamp(min=0.0)", "rise = excess - self._excess", ["tests/safety/test_multipliers.py"]),
        ("self._budgets.clamp(min=gains.floor_kwh)", "(self._budgets + 1e-9)", ["tests/safety/test_multipliers.py"]),
        ("(self._accumulated + excess)", "(self._accumulated + excess.mean(0))", ["tests/safety/test_multipliers.py"]),
        (
            "(self._accumulated + excess)",
            "(self._accumulated + excess.mean(1, keepdim=True))",
            ["tests/safety/test_multipliers.py"],
        ),
        ("self._excess = excess\n", "pass\n", ["tests/safety/test_multipliers.py"]),
        (', self._checked(state["excess"])', ", self._excess", ["tests/safety/test_multipliers.py"]),
        ("or not values.isfinite().all()", "", ["tests/safety/test_multipliers.py"]),
        ("values.shape != self._budgets.shape or ", "", ["tests/safety/test_multipliers.py"]),
        ("return values.to(self._budgets)", "return values", ["tests/safety/test_multipliers.py"]),
    ],
    "projection.py": [
        (
            "power_kw - np.nan_to_num(requested_kw)",
            "power_kw - requested_kw",
            [
                "tests/safety/test_projection_layer.py",
                "tests/safety/test_shield.py",
                "tests/safety/test_monitoring.py",
                "tests/contracts/test_every_component.py",
            ],
        ),
        ("np.nan_to_num(requested_kw)", "requested_kw", ["tests/safety/test_projection.py"]),
        ("np.where(low[..., 1:] > 0.0, 0.0, least_kw)", "least_kw", ["tests/safety/test_projection.py"]),
        (
            "return power, np.maximum(excess, of_units.sum((1, 2)))",
            "return power, excess",
            ["tests/safety/test_projection.py", "tests/safety/test_projection_properties.py"],
        ),
        ("if self._deadline:", "if True:", ["tests/safety/test_projection_layer.py", "tests/contracts"]),
        (
            "np.maximum(limits.deadline_low_kw - power_kw[..., 1:], 0.0)",
            "limits.deadline_low_kw - power_kw[..., 1:]",
            ["tests/safety/test_projection_layer.py"],
        ),
        (", least_kw=case.view.devices.least_kw", "", ["tests/safety/test_projection_layer.py"]),
        ("deadline=self._deadline", "deadline=False", ["tests/safety/test_projection_layer.py"]),
        (
            "np.minimum(np.clip(limits.unit_low_kw, -HUGE_KW, HUGE_KW), high)",
            "np.clip(limits.unit_low_kw, -HUGE_KW, HUGE_KW)",
            ["tests/safety/test_projection.py", "tests/safety/test_projection_properties.py"],
        ),
    ],
}

SEARCH = ["tests/safety/test_projection.py", "tests/safety/test_projection_properties.py"]
MUTANTS["_nearest.py"] = [
    ("moving += low < power < high", "moving += 1", SEARCH),
    ("if least < home < most:", "if True:", SEARCH),
    ("left = max(left, cut)", "pass", SEARCH),
    ("right = min(right, cut)", "pass", SEARCH),
    ("if not left < cut < right:", "if False:", SEARCH),
    ("if following > 0:", "if False:", SEARCH),
    ("CLOSE_KW = 1e-11", "CLOSE_KW = 1e-5", [*SEARCH, "tests/safety/test_optimality.py"]),
    ("MOST_STEPS = 200", "MOST_STEPS = 5", [*SEARCH, "tests/safety/test_optimality.py"]),
    ("most[b] = min(max(homes[1][b], bottom), top)", "most[b] = homes[1][b]", SEARCH),
    ("least[b] = min(max(homes[0][b], bottom), most[b])", "least[b] = min(max(homes[0][b], bottom), top)", SEARCH),
    ("target = min(max(target, least.sum()), most.sum())", "pass", SEARCH),
    ("late = late or floor[b, 1 + d] > low[b, 1 + d]", "late = False", SEARCH),
    ("floor = np.minimum(floor, power)", "pass", SEARCH),
    ("floor, late = low.copy(), False", "floor, late = low, False", SEARCH),
    ("return max(of_homes, community[0] - total, total - community[1])", "return of_homes", SEARCH),
    (
        "return max(of_homes, community[0] - total, total - community[1])",
        "return max(community[0] - total, total - community[1], 0.0)",
        SEARCH,
    ),
    ("min(least_kw[b, d] - ROUNDING_KW, smallest)", "least_kw[b, d] - ROUNDING_KW", SEARCH),
    ("min(least_kw[b, d] - ROUNDING_KW, smallest)", "min(least_kw[b, d], smallest)", SEARCH),
    ("if short > ROUNDING_KW and start <= top:", "if False:", SEARCH),
    ("if short > ROUNDING_KW and start <= top:", "if short > ROUNDING_KW:", SEARCH),
    ("if _excess(power, homes, community) > short - ROUNDING_KW:", "if False:", SEARCH),
    ("low[b, i], high[b, i] = bottom, 0.0", "high[b, i] = 0.0", SEARCH),
    ("excess[n] = beyond if beyond > ROUNDING_KW else 0.0", "excess[n] = beyond", SEARCH),
    ("_total(asked, units, (least, most), 0.0)[0]", "_total(asked, units, homes, 0.0)[0]", SEARCH),
    (
        "floor[b, 1 + d] = min(max(deadline_low[b, d], low[b, 1 + d]), high[b, 1 + d])",
        "floor[b, 1 + d] = deadline_low[b, d]",
        SEARCH,
    ),
]


class Changed(importlib.abc.MetaPathFinder, importlib.abc.SourceLoader):
    """Gives one module with other source. Nothing is written, so the worktree never holds broken code."""

    def __init__(self, module, file, source):
        self.module, self.file, self.source = module, str(file), source

    def find_spec(self, name, path, target=None):
        if name == self.module:
            return importlib.util.spec_from_file_location(name, self.file, loader=self)
        return None

    def get_filename(self, name):
        return self.file

    def get_data(self, path):
        if path != self.file:
            raise OSError(path)
        return self.source.encode()

    def path_stats(self, path):
        raise OSError(path)  # so that no bytecode is read or written


def child(name, source, tests, output):
    os.dup2(output, 1)
    os.dup2(output, 2)
    module = "energypilot.safety." + name.removesuffix(".py")
    if name == "_nearest.py":
        import numba

        numba.config.DISABLE_JIT = True
    sys.meta_path.insert(0, Changed(module, SAFETY / name, source))
    settings.register_profile("quick", deadline=None, phases=[Phase.explicit, Phase.generate], database=None)
    try:
        code = int(
            pytest.main(
                [
                    "-x",
                    "-q",
                    "--no-header",
                    "--tb=line",
                    "-p",
                    "no:cacheprovider",
                    "-W",
                    "ignore::pytest.PytestAssertRewriteWarning",
                    "--hypothesis-profile",
                    "quick",
                    *tests,
                ]
            )
        )
    except BaseException:
        traceback.print_exc()
        code = 98
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import energypilot.simulation.batch  # noqa: E402
import energypilot.simulation.episode  # noqa: E402
import energypilot.cli  # noqa: E402
import torch  # noqa: E402

assert not [name for name in sys.modules if name.startswith(("energypilot.safety.", "tests."))]
MOST_SECONDS = 150
part, parts = (int(n) for n in sys.argv[1].split("/"))
only = set(sys.argv[2:])
jobs = [(name, *mutant) for name, mutants in MUTANTS.items() if not only or name in only for mutant in mutants]
jobs = jobs[part::parts]
begin, tally, running = time.time(), {}, {}


def finish(pid, code):
    name, old, new, file, _ = running.pop(pid)
    file.seek(0)
    text = file.read().decode(errors="replace")
    verdict = {0: "ALIVE", 1: "caught"}.get(code, f"code {code}")
    tally[verdict] = tally.get(verdict, 0) + 1
    why = next((line for line in text.splitlines() if line.startswith(("FAILED", "ERROR", "E "))), "")
    print(f"{verdict:7s}{name}: {old[:58]!r} -> {new[:48]!r}  {why[:150]}", flush=True)
    if code not in (0, 1):
        print(text[-600:], flush=True)


def wait_one():
    while True:
        pid, status = os.waitpid(-1, os.WNOHANG)
        if pid:
            finish(pid, os.waitstatus_to_exitcode(status))
            return
        for pid, job in list(running.items()):
            if time.time() - job[4] > MOST_SECONDS:
                os.kill(pid, 9)
                os.waitpid(pid, 0)
                finish(pid, -9)
                return
        time.sleep(0.05)


for name, old, new, tests in jobs:
    whole = (SAFETY / name).read_text()
    if whole.count(old) < 1:
        print(f"?? {name}: not found: {old[:70]!r}", flush=True)
        continue
    while len(running) >= 4:
        wait_one()
    file = tempfile.TemporaryFile()
    sys.stdout.flush()
    pid = os.fork()
    if pid == 0:
        try:
            child(name, whole.replace(old, new, 1), tests, file.fileno())
        finally:
            os._exit(99)
    running[pid] = (name, old, new, file, time.time())
while running:
    wait_one()
print(f"{tally}, {time.time() - begin:.0f} s")
