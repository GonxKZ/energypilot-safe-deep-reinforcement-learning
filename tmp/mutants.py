"""Break the code one way at a time and see whether some test notices: mutants.py <shard> <shards>"""
import re
import subprocess
import sys
from pathlib import Path

E = Path("src/energypilot/estimation")
MUTANTS = [
    ("_weekly.py", "student.ppf(0.975, len(count) - 1)", "student.ppf(0.975, len(count))"),
    ("_weekly.py", "student.ppf(0.975,", "student.ppf(0.95,"),
    ("_weekly.py", "means.std()", "means.std(correction=0)"),
    ("_weekly.py", "if len(count) < 2:", "if len(count) < 1:"),
    ("_weekly.py", "windows.double()) / count", "windows.double())"),
    ("_weights.py", "return log_pi[member].view", "return log_pi[0].view"),
    ("_weights.py", " - data.log_mu.double()", ""),
    ("_weights.py", "(2 * total - (2", "(total - (2"),
    ("_weights.py", "torch.where(total.isneginf(), 0, (2 * total - (2 * log_weight).logsumexp(0)).exp())", "(2 * total - (2 * log_weight).logsumexp(0)).exp()"),
    ("_weights.py", "before = torch.cat([torch.zeros_like(log_weight[:, :1]), log_weight[:, :-1]], 1)", "before = log_weight"),
    ("_weights.py", "what.double() - q.double()", "what.double()"),
    ("_weights.py", "(before, v.double())", "(before, 0 * v.double())"),
    ("_weights.py", "1 / (len(count) * count[where]).double()[:, None]", "torch.full_like(log_weight[:, :1], 1 / len(where) / len(count) * len(count)).double()"),
    ("_weights.py", "said += mean + relative * (term - mean)", "said += relative * term"),
    ("_weights.py", "relative = torch.where(total.isneginf(), 0, (weight - total).exp())", "relative = (weight - total).exp()"),
    ("_weights.py", "if not normalized:", "if normalized:"),
    ("_weights.py", "for networks in range(member + 1, member + 513):", "for networks in range(member + 1, member + 2):"),
    ("_support.py", "NEIGHBOUR = 5", "NEIGHBOUR = 4"),
    ("_support.py", "RARE = 0.01", "RARE = 0.05"),
    ("_support.py", "distance[torch.arange(len(part)), part] = torch.inf", "pass"),
    ("_support.py", "data.action.flatten(0, 1) * active", "data.action.flatten(0, 1)"),
    ("_support.py", "proposal.flatten(0, 1) * active", "proposal.flatten(0, 1)"),
    ("_support.py", "same = kind == numbers", "same = kind >= numbers"),
    ("_support.py", "if there == here:", "if there == here > 0:"),
    ("_support.py", "if here else inf", "if here else 1.0"),
    ("_support.py", "if data.log_mu.isnan().any():", "if data.log_mu.isnan().all():"),
    ("_support.py", "1 - float(inside) / kind.numel()", "float(inside) / kind.numel()"),
    ("_support.py", "scale = recorded.std(0).clamp(min=0.05)", "scale = torch.ones_like(recorded[0])"),
    ("_support.py", "[:rows].to", "[:7].to"),
    ("_evidence.py", "(drawn[member] * active)", "(drawn[0] * active)"),
    ("_evidence.py", "(drawn[member] * active)", "(drawn[member])"),
    ("_evidence.py", "torch.arange(q.shape[-1] + 1, 1, -1", "torch.arange(q.shape[-1], 0, -1"),
    ("_evidence.py", "torch.arange(q.shape[-1] + 1, 1, -1", "torch.arange(q.shape[-1] + 2, 2, -1"),
    ("_evidence.py", "torch.arange(q.shape[-1] + 1, 1, -1", "(q.shape[-1] + 1) * torch.ones(q.shape[-1]"),
    ("_evidence.py", "what = 0 if budget is None else 1 + budget", "what = 0"),
    ("_evidence.py", "(q.abs() <= most) & (v.abs() <= most)", "(q.abs() <= most)"),
    ("_evidence.py", "(q.abs() <= most) & (v.abs() <= most)", "(v.abs() <= most)"),
    ("_evidence.py", "proposal[0, :, :-1]", "proposal[0, :, 1:]"),
    ("_evidence.py", "self.log_ratio.cumsum(1)).min()", "self.log_ratio.cumsum(1)).max()"),
    ("_evidence.py", "return action[:1] if bool((action == action[:1]).all()) else action", "return action[:1]"),
    ("_evidence.py", "if budget not in range(budgets):", "if False:"),
    ("_evidence.py", 'for name in ("obs", "action", "active", "reward", "cost"):', 'for name in ("obs", "action", "active"):'),
    ("_fits.py", "data.action * data.active[:, :-1]", "data.action"),
    ("_fits.py", "there[:, 1:].flatten(0, 1)", "there[:, :-1].flatten(0, 1)"),
    ("_fits.py", "+ left * usual for at", "for at"),
    ("_fits.py", "now + then @ weights[-1]", "now + then @ weights[0]"),
    ("_fits.py", ".std(0).clamp(min=0.05)", ".std(0).clamp(min=1e-9)"),
    ("_fits.py", "/ len(proposal)", "/ 1"),
    ("_fits.py", "Generator().manual_seed(seed), len(middle)", "Generator().manual_seed(0), len(middle)"),
    ("_networks.py", "pad(then[:, :, :-1], (0, 0, 1, 0))", "0 * pad(then[:, :, :-1], (0, 0, 1, 0))"),
    ("_networks.py", "later[policy, draw, row]", "later[0 * policy, draw, row]"),
    ("_networks.py", "old.lerp_(new, settings.follows)", "old.lerp_(new, 0.0)"),
    ("_networks.py", "seen[first : first + fits]", "seen[: fits]"),
    ("_networks.py", "@torch.enable_grad()", ""),
    ("_reading.py", "evidence.outside > limits.most_outside", "evidence.outside >= 1"),
    ("_reading.py", "if self.weighs and ", "if "),
    ("_reading.py", "limits.rule_cost * rows", "limits.rule_cost"),
    ("_reading.py", "weekly_interval(what.sum(1), weeks)[0]", "1.0"),
    ("_reading.py", "max(starts) - min(starts)", "max(starts) - starts[0]"),
    ("_reading.py", "if isnan(evidence.outside):", "if False:"),
    ("_reading.py", "if wild:", "if False:"),
    ("_reading.py", "apart / reference if reference else apart", "apart / reference"),
    ("_reading.py", "< limits.least_effective", "< limits.least_effective / 10"),
    ("importance.py", "if self._normalized and log_weight.isneginf().all(0).any():", "if False:"),
    ("importance.py", "0 * what, 0 * what", "q, v"),
    ("importance.py", "week, normalized=self._normalized", "week, normalized=True"),
    ("doubly_robust.py", "normalized=self._normalized", "normalized=True"),
    ("fitted_q.py", "return v[:, 0]", "return q[:, 0]"),
    ("_problem.py", "(1 - charge) * capacity_kwh / efficiency", "(1 - charge) * capacity_kwh"),
    ("_problem.py", "WEAR * meter.abs()", "0 * meter.abs()"),
    ("_problem.py", "SELL * (-bought).clamp(min=0)", "0 * bought"),
    ("_problem.py", "sliding_window_view(series[:, 1:], AHEAD", "sliding_window_view(series[:, :-1], AHEAD"),
    ("_problem.py", "np.sqrt(np.arange(1, AHEAD + 1) / AHEAD)", "1"),
    ("_problem.py", "self._tries / len(POWERS_KW)", "self._tries"),
    ("_problem.py", "torch.arange(windows) * rows // (7 * 24)", "torch.arange(windows) // 7"),
    ("_problem.py", "torch.where(place == place.round(), known, 0.0)", "known"),
    ("_exam.py", 'seen.sort("gain", "stays", descending=True)', 'seen.sort("gain", descending=True)'),
    ("_exam.py", '.fill_nan(-float("inf"))', '.fill_nan(float("inf"))'),
    ("_exam.py", '.fill_null(kept)', '.fill_null(best)'),
    ("_exam.py", '["reward"][0]) / settings.rows', '["reward"][0])'),
    ("_exam.py", 'evidence["fitted-q"][number]', 'evidence["fitted-q"][0]'),
    ("_exam.py", 'FittedQ(heard).read(seen[number], budget=budget)', 'FittedQ(heard).read(seen[0], budget=budget)'),
    ("_exam.py", 'float(total.std()) / count**0.5', 'float(total.std())'),
    ("_exam.py", '0.85 * CAPACITY_KWH, "efficiency": 0.88', 'CAPACITY_KWH, "efficiency": 0.95'),
    ("_exam.py", '.otherwise(-1.0)', '.otherwise(1.0)'),
    ("_exam.py", 'round(1000 * settings.tries), 1 + repetition', 'round(1000 * settings.tries), 1'),
    ("_exam.py", 'normalized=normalized) for normalized in (True, False)', 'normalized=True) for normalized in (True, False)'),
    ("_exam.py", 'replace(data, obs=data.obs[..., :FEW])', 'data'),
]


def main(shard: int, shards: int) -> None:
    survived = 0
    for number, (name, old, new) in enumerate(MUTANTS):
        if number % shards != shard or old == new:
            continue
        file = E / name
        code = file.read_text()
        if code.count(old) != 1:
            print(f"?? {name}: {old!r} is there {code.count(old)} times", flush=True)
            continue
        file.write_text(code.replace(old, new))
        done = subprocess.run(["uv", "run", "--no-sync", "pytest", "-x", "-q", "-n", "4", "--no-header", "-p", "no:cacheprovider", "tests/estimation"], capture_output=True, text=True, check=False)
        file.write_text(code)
        first = re.search(r"^(?:FAILED|ERROR) (\S+)", done.stdout, re.MULTILINE)
        survived += done.returncode == 0
        print(f"{'SURVIVED' if done.returncode == 0 else 'killed  '} {name}: {old[:70]!r} -> {new[:50]!r}  {first[1].split('::')[-1] if first else done.returncode}", flush=True)
    print(f"{survived} survived")


main(int(sys.argv[1]), int(sys.argv[2]))
