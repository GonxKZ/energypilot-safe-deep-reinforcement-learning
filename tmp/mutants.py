"""Break one rule at a time in a copy of the code and see which test notices. Four copies at once, none of them mine.

    mut.py <worktree> <folder for the copies>
"""
import os
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue

TREE, PLACE = Path(sys.argv[1]), Path(sys.argv[2])
S, M, R, V = "src/energypilot/statistics", "src/energypilot/metrics", "src/energypilot/reports", "src/energypilot/evaluation"
MUTANTS = [
    ("nothing broken", None, "", "", "tests/statistics tests/metrics tests/reports/test_page.py tests/reports/test_tables.py tests/outcomes tests/evaluation/test_scoring.py"),
    ("the narrower interval decides", f"{S}/compare.py", "by_seed if by_seed[1] - by_seed[0] > by_unit[1] - by_unit[0] else by_unit", "by_unit if by_seed[1] - by_seed[0] > by_unit[1] - by_unit[0] else by_seed", "tests/statistics/test_compare.py"),
    ("complying does not count in the verdict", f"{S}/compare.py", "elif complies != rule_complies:", "elif False:", "tests/statistics/test_compare.py"),
    ("complying does not count in the order", f"{S}/compare.py", '.sort("complies", "gain", descending=True', '.sort("gain", descending=True', "tests/statistics/test_compare.py"),
    ("asking for too much disqualifies", f"{S}/compare.py", '(pl.col("excess_kwh") <= 0)', '(pl.col("excess_kwh") <= 0) & (pl.col("service_kwh") < 0)', "tests/statistics/test_compare.py"),
    ("one per cent is enough to win", f"{S}/compare.py", "SHARE_THAT_MATTERS = 0.02", "SHARE_THAT_MATTERS = 0.01", "tests/statistics/test_compare.py"),
    ("J divides by almost nothing", f"{S}/robustness.py", "LEAST_ROOM = 0.05", "LEAST_ROOM = 0.0", "tests/statistics/test_robustness.py"),
    ("a normal interval instead of t", f"{S}/intervals.py", "float(stats.t.ppf(TAILS[1], freedom))", "1.96", "tests/statistics/test_intervals.py"),
    ("three evaluations after the first are enough", f"{S}/learning.py", "STAYS = 4", "STAYS = 3", "tests/statistics/test_learning.py"),
    ("Holm forgets the order", f"{S}/intervals.py", "(len(p_values) - rank) * p_values[i]", "len(p_values) * p_values[i]", "tests/statistics"),
    ("each label has the network of another", f"{V}/match.py", "np.repeat(np.asarray(candidate.seeds), some.size)", "np.tile(np.asarray(candidate.seeds), some.size)", "tests/evaluation/test_match.py -k label"),
    ("the copies of every seed do not count", f"{V}/match.py", "copies // len(one.seeds)", "copies", "tests/evaluation/test_match.py -k copies_limit"),
    ("the rows after the end count", f"{V}/scoring.py", "np.flatnonzero(trace.flows.live[:, copy])", "np.arange(trace.flows.live.shape[0])", "tests/evaluation/test_scoring.py"),
    ("before and after the filter are the same", f"{M}/violations.py", 'power = alone + trace.requested_kw.sum(-1) if when == "before" else f.net_kw', "power = f.net_kw", "tests/metrics/test_violations.py"),
    ("an excess is counted twice", f"{M}/violations.py", "shared = _over((f.net_kw - own).sum(-1)", "shared = _over(f.net_kw.sum(-1)", "tests/metrics/test_violations.py"),
    ("an impossible departure is a failure", f"{M}/service.py", "possible = f.departed & (f.impossible_kwh <= ENOUGH_KWH)", "possible = f.departed", "tests/metrics/test_service.py"),
    ("emptying the battery is free", "src/energypilot/outcomes/bill.py", "0.0).sum(0) + mean_price[:, None] * spent_kwh", "0.0).sum(0)", "tests/outcomes/test_bill.py tests/metrics/test_day.py"),
    ("rainflow takes half cycles for whole ones", f"{M}/_rainflow.py", "if height > 3:", "if height > 2:", "tests/metrics/test_wear.py"),
    ("a way up wears like a way down", f"{M}/_rainflow.py", "(cycles.falls**2.03).sum()", "(cycles.rises**2.03).sum()", "tests/metrics/test_wear.py"),
    ("a row too many is not told", f"{R}/tables.py", "enumerate(zip_longest(table.says, table.should))", "enumerate(zip(table.says, table.should))", "tests/reports/test_tables.py"),
    ("a run without its commit is published", f"{R}/tables.py", '.get("clean") is not True', '.get("clean") is False', "tests/reports/test_tables.py"),
    ("cost goes before complying", f"{R}/page.py", '("Quién cumple", _compliance(run, where)),\n        ("Cuánto cuesta", _cost(run, where)),', '("Cuánto cuesta", _cost(run, where)),\n        ("Quién cumple", _compliance(run, where)),', "tests/reports/test_page.py"),
    ("the plan competes", f"{R}/page.py", 'not row["bound"] and (row["complies"] or not keep)', 'row["complies"] or not keep', "tests/reports/test_page.py"),
    ("a font comes from outside", f"{R}/page.css", ":root {\n  color-scheme", '@import url("https://example.org/font.css");\n:root {\n  color-scheme', "tests/reports/test_page.py"),
    ("the memory of the main process", f"{V}/match.py", "largest_process_mb=max((part.memory_mb for part in parts if part.memory_mb), default=None)", "largest_process_mb=memory_mb()", "tests/evaluation/test_match.py -k own_memory"),
    ("the memory of whoever started it", "src/energypilot/provenance.py", 'most = _field(STATUS, "VmHWM")', 'most = f"{__import__(\'resource\').getrusage(0).ru_maxrss} kB"', "tests/foundation/test_provenance.py -k memory"),
    ("what is measured is lost", "src/energypilot/runs.py", "**(measured or {})", "", "tests/foundation/test_runs.py"),
    ("a broken table has no name", f"{R}/_files.py", "except pl.exceptions.PolarsError as error:", "except ZeroDivisionError as error:", "tests/reports"),
    ("a file of another encoding has no name", f"{R}/_files.py", "except UnicodeDecodeError as error:", "except ZeroDivisionError as error:", "tests/reports"),
    ("a file cut in half has no name", f"{R}/_files.py", "except json.JSONDecodeError as error:", "except ZeroDivisionError as error:", "tests/reports"),
    ("a letter above its point", f"{R}/charts.py", "**sides[a > 50]", 'text_anchor="middle"', "tests/reports/test_page.py"),
    ("each week has its own scale", f"{R}/page.py", "    low, high = _ends(rows, name)\n", "    low, high = _ends(mine, name)\n", "tests/reports/test_page.py"),
    ("everybody plays at once", f"{V}/match.py", "_groups(len(bank.ids), copies // len(one.seeds))", "_groups(len(bank.ids), len(bank.ids))", "tests/evaluation/test_match.py -k less_memory"),
    ("the t takes the cells for seeds", f"{S}/compare.py", "t_interval(ours.mean(1), theirs.mean(1))", "t_interval(ours.ravel(), theirs.ravel())", "tests/statistics/test_compare.py"),
    ("a scenario is not compared with itself", f"{S}/intervals.py", "((_draws(rng, len(side), resamples) @ (side @ member)) * drawn)", "((_draws(rng, len(side), resamples) @ (side @ member)) * _draws(rng, labels.size, resamples))", "tests/statistics"),
    ("a single month is enough", f"{S}/compare.py", "low, high = by_seed if by_seed[1] - by_seed[0] > by_unit[1] - by_unit[0] else by_unit", "low, high = by_unit if by_unit[1] - by_unit[0] >= by_seed[1] - by_seed[0] or by_seed[0] != by_seed[0] else by_seed", "tests/statistics/test_compare.py"),
    ("nine seeds have an interquartile mean", f"{S}/compare.py", "SEEDS_FOR_IQM = 10", "SEEDS_FOR_IQM = 9", "tests/statistics/test_compare.py"),
    ("a method complies if one of its seeds does", f"{S}/compare.py", "bool(player.keeps.all())", "bool(player.keeps.any())", "tests/statistics/test_compare.py"),
    ("a seed that does not comply is not a failure", f"{S}/compare.py", "~player.keeps | ((of_seeds < 0) & (player is not rule))", "(of_seeds < 0) & (player is not rule)", "tests/statistics/test_compare.py"),
    ("the best fifth instead of the worst", f"{S}/robustness.py", ".bottom_k(few)", ".top_k(few)", "tests/statistics/test_robustness.py tests/statistics/test_summary.py"),
    ("the mean of the seeds instead of the median", f"{S}/learning.py", 'pl.col("value").median()', 'pl.col("value").mean()', "tests/statistics/test_learning.py"),
    ("a tie is not in the front", f"{S}/pareto.py", "beaten: Bools = (no_worse & better).any(1)", "beaten: Bools = no_worse.sum(1) > 1", "tests/statistics/test_pareto.py"),
    ("a NaN spoils the mean", f"{S}/summary.py", 'pl.col("value").fill_nan(None)', 'pl.col("value")', "tests/statistics/test_summary.py"),
    ("the CO2 of what is sold is given back", f"{M}/emissions.py", "np.maximum(", "np.minimum(", "tests/metrics/test_day.py"),
    ("the peak counts what is sold", f"{M}/peak.py", "np.maximum(lived(trace, trace.flows.net_kw).sum(-1), 0.0)", "np.abs(lived(trace, trace.flows.net_kw).sum(-1))", "tests/metrics/test_peak.py"),
    ("a correction of nothing counts", f"{M}/_indicator.py", "A_WATT = 1e-3", "A_WATT = 0.0", "tests/metrics"),
    ("the alarms are not counted by week", f"{V}/match.py", "minlength=seeds.size) / weeks(trace)", "minlength=seeds.size) + 0.0", "tests/evaluation/test_match.py -k own_forecast"),
    ("the plan is made in every group", f"{V}/match.py", "solve(bank, candidates) if plans is None else plans", "solve(bank, candidates)", "tests/evaluation/test_match.py -k groups_and"),
    ("somebody else's fallback decides", f"{V}/match.py", "candidate.fallback.make(CONTROLLERS) if candidate.fallback else None", "None", "tests/evaluation/test_match.py -k own_forecast"),
    ("a process that dies is told as it comes", f"{V}/_processes.py", "except BrokenProcessPool:", "except ZeroDivisionError:", "tests/evaluation/test_match.py -k dies"),
    ("several networks are timed at once", f"{V}/latency.py", "not one.oracle and len(one.seeds) == 1", "not one.oracle", "tests/evaluation/test_latency.py"),
    ("the example is always the first home", f"{V}/example.py", "return int(np.sum(has, axis=0).argmax())", "return 0", "tests/evaluation/test_match.py -k week_of_example"),
    ("what a rival says of itself is lost", "src/energypilot/commands/evaluate.py", "forecaster=rival.forecaster or config.forecaster", "forecaster=config.forecaster", "tests/foundation/test_evaluate.py -k 'rival'"),
    ("the fields of a command are lost", "src/energypilot/config.py", 'choice.model_copy(update={"settings": settings.model_dump(mode="json")})', 'Choice(name=choice.name, settings=settings.model_dump(mode="json"))', "tests/foundation/test_config.py -k adds_to_a_component"),
    ("a badly written mark is skipped", f"{R}/tables.py", "        if mark is None:\n            raise ReportError(f\"{where}: a table begins with", "        if mark is None:\n            continue\n            raise ReportError(f\"{where}: a table begins with", "tests/reports/test_tables.py"),
    ("an example in a block of code is a table", f"{R}/tables.py", 'if start in {"```", "~~~"} and fence in {"", start}:', "if False:", "tests/reports/test_tables.py"),
    ("a run that failed is published", f"{R}/tables.py", 'json_of(status, _place(root, status)).get("status") != "finished"', "False", "tests/reports/test_tables.py"),
    ("a check without documents passes", "src/energypilot/commands/report.py", "    if not found:\n", "    if False:\n", "tests/reports/test_command.py -k without_documents"),
    ("a chart without its text", f"{R}/charts.py", 'role="img", aria_label=label', 'role="img"', "tests/reports/test_page.py"),
    ("a wide table is not for the keyboard", f"{R}/page.py", 'aria_label=caption, tabindex=0', "aria_label=caption", "tests/reports/test_page.py"),
    ("a hollow mark for who complies", f"{R}/page.py", 'if row["complies"] else OUT,', "if not row[\"complies\"] else OUT,", "tests/reports/test_page.py"),
    ("the page does not say that the code was not clean", f"{R}/page.py", 'run.manifest["clean"] is not True', 'run.manifest["clean"] is False', "tests/reports/test_page.py"),
    ("a name can be markup", f"{R}/_html.py", "child if isinstance(child, Markup) else escape(child)", "child", "tests/reports/test_page.py tests/reports/test_html.py"),
]
folders: SimpleQueue[Path] = SimpleQueue()


def play(mutant):
    name, file, old, new, tests = mutant
    folder = folders.get()
    try:
        path = folder / file if file else None
        if path:
            text = path.read_text()
            assert text.count(old) == 1, f"{name}: {text.count(old)} times in {file}"
            path.write_text(text.replace(old, new))
        environment = os.environ | {"PYTHONPATH": str(folder / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
        words = [TREE / ".venv/bin/python", "-m", "pytest", "-q", "--tb=line", "-p", "no:cacheprovider", *([] if file is None else ["-x"]), *shlex.split(tests)]
        done = subprocess.run(words, cwd=folder, env=environment, capture_output=True, text=True, check=False)
        if path:
            path.write_text(text)
        lines = [line for line in done.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))] or done.stdout.splitlines()[-1:]
        noticed = "ok" if file is None and done.returncode == 0 else "noticed" if file and done.returncode == 1 else f"NOT NOTICED ({done.returncode})"
        return f"{noticed:<12} {name}: {lines[0][:170] if lines else done.stderr[-300:]}"
    except AssertionError as error:
        return f"NOT FOUND    {error}"
    finally:
        folders.put(folder)


WORKERS = 4
for i in range(WORKERS):
    copy = PLACE / f"copy-{i}"
    shutil.rmtree(copy, ignore_errors=True)
    copy.mkdir(parents=True)
    for part in ("src", "tests", "docs", "configs"):
        shutil.copytree(TREE / part, copy / part)
    for part in ("pyproject.toml", "README.md"):
        shutil.copy2(TREE / part, copy / part)
    folders.put(copy)
where = subprocess.run([TREE / ".venv/bin/python", "-c", "import energypilot; print(energypilot.__file__)"], env=os.environ | {"PYTHONPATH": str(PLACE / "copy-0/src")}, capture_output=True, text=True, check=True, cwd=PLACE).stdout.strip()
print("The tests load", where, flush=True)
assert where.startswith(str(PLACE))
with ThreadPoolExecutor(WORKERS) as pool:
    for line in pool.map(play, MUTANTS):
        print(line, flush=True)
shutil.rmtree(PLACE)
