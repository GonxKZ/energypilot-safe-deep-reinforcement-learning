"""The exam of the estimators: what they say of eight policies whose true value can be computed.

The record comes from a rule that from time to time tries any power. Every method says what each policy would obtain, and the
policy plays on its own to find out the truth. What came out is told in docs/evaluacion-offline.md.
"""

import shlex
import sys
from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch
from pydantic import Field, JsonValue
from torch import Generator, Tensor

from energypilot import provenance
from energypilot.contracts.learning import Trajectories
from energypilot.estimation._evidence import Evidence, fit, gather, propose
from energypilot.estimation._fits import regress
from energypilot.estimation._problem import CAPACITY_KWH, FEW, POLICIES, Habit, draw_series, draw_start, hour_of, play
from energypilot.estimation._reading import EvidenceSettings, RegressionSettings
from energypilot.estimation._weekly import weekly_interval
from energypilot.estimation.doubly_robust import DoublyRobust
from energypilot.estimation.fitted_q import FittedQ
from energypilot.estimation.importance import Importance, WeightedSettings
from energypilot.registry import Settings
from energypilot.runs import write_json, write_whole

RECORDS = "rule"  # who makes the record, and who stays if nothing seems better
BUDGETS = {"reward": None, "over_kwh": 0}  # what is asked about every policy
BATTERIES = {
    "replay": {},
    "replay-wrong-battery": {"capacity_kwh": 0.85 * CAPACITY_KWH, "efficiency": 0.88},  # somebody measured it badly
}
TOGETHER = 2000  # windows of the truth that fit in memory at once

type Row = dict[str, float | str | bool]


class ExamSettings(Settings):
    rows: int = Field(default=24, ge=24, multiple_of=24)  # of a window
    tries: float = Field(default=0.2, gt=0, le=1)  # how often the control of the record does any of the five things
    weeks: int = Field(default=52, ge=2)  # of record
    repetitions: int = Field(default=20, ge=1)  # each with its own record
    truth_windows: int = Field(default=20_000, ge=2)
    seed: int = Field(default=0, ge=0)
    evidence: EvidenceSettings = EvidenceSettings()
    regression: RegressionSettings = RegressionSettings()  # the other way to fit


def by_hand(pairs: Tensor) -> Tensor:
    """The functions of the first study, chosen for this problem: 61 of the state, for each of the five powers."""
    charge, price, net, sun = pairs.double()[..., :4].unbind(-1)
    hour, bought = torch.nn.functional.one_hot(hour_of(pairs), 24).double(), net.clamp(min=0)
    others = [charge**0, charge, charge**2, charge**3, price, net, bought, sun]
    others += [price * net, price * bought, charge * net, charge * price, charge * sun]
    state = torch.cat([hour, hour * charge[..., None], torch.stack(others, -1)], -1)
    power = torch.nn.functional.one_hot((2 * pairs[..., -1] + 2).round().long(), 5).double()
    return (power[..., None] * state[..., None, :]).flatten(-2)


def marks(answers: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """One row for every quantity and method. Errors and regrets are shares of what separates the best policy from the worst.

    ``regret`` is what is lost by choosing the policy that comes out best. ``regret_heeding`` is the same for whoever only looks
    at the reliable answers and, if there are none, keeps the control that made the record.
    """
    asked, sign = ["quantity", "method"], pl.when(pl.col("quantity") == "reward").then(1.0).otherwise(-1.0)
    true = truth.unpivot(list(BUDGETS), index="policy", variable_name="quantity", value_name="true")
    seen = answers.join(true, on=["policy", "quantity"]).with_columns(
        spread=(pl.col("true").max() - pl.col("true").min()).over(asked),
        gain=(sign * pl.col("value")).fill_nan(-float("inf")),  # of what is spent, the least is the best
        worth=sign * pl.col("true"),
        stays=pl.col("policy") == RECORDS,
        inside=pl.col("true").is_between("low", "high"),
    )
    seen = seen.with_columns(error=((pl.col("value") - pl.col("true")).abs() / pl.col("spread")).fill_nan(None))
    best, kept = pl.col("worth").max(), pl.col("worth").filter("stays").first()
    times = (
        seen.sort("gain", "stays", descending=True)
        .group_by(*asked, "repetition", maintain_order=True)
        .agg(
            pl.col("error").mean(),
            order=pl.corr("gain", "worth", method="spearman").fill_nan(None),
            regret=(best - pl.col("worth").first()) / pl.col("spread").first(),
            regret_heeding=(best - pl.col("worth").filter("reliable").first().fill_null(kept)) / pl.col("spread").first(),
        )
    )
    alone = seen.group_by(asked).agg(
        missing=pl.col("value").is_nan().mean(),  # of the answers, those without any value. They are in no error
        error_95=pl.col("error").quantile(0.95, "linear"),
        covered=pl.col("inside").mean(),
        refused=(~pl.col("reliable")).mean(),
        error_reliable=pl.col("error").filter("reliable").mean(),
        error_refused=pl.col("error").filter(~pl.col("reliable")).mean(),
    )
    return (
        times.group_by(asked)
        .agg(
            repetitions=pl.len(),
            error=pl.col("error").mean(),
            error_sd=pl.col("error").std(),
            order=pl.col("order").mean(),
            regret=pl.col("regret").mean(),
            regret_heeding=pl.col("regret_heeding").mean(),
        )
        .join(alone, on=asked)
        .sort(asked, descending=[True, False])
    )


def examine(settings: ExamSettings, folder: Path, *, where: str = "cpu", tell: Callable[[str], object] = lambda _: None) -> None:
    """Leave in ``folder`` the truth, every answer, the signals behind them, the marks and where all of it comes from."""
    torch.empty(0, device=where)  # without that card, better to fail now than after computing the truth
    folder.mkdir(parents=True, exist_ok=True)
    began, started, origin = perf_counter(), datetime.now().astimezone(), provenance.source()
    pace = provenance.Pace()
    with pace, torch.no_grad():
        truth = _rounded(_truth(settings))
        tell(f"the truth, {perf_counter() - began:.0f} s")
        answers, signals = list[Row](), list[Row]()
        cost = -float(truth.filter(policy=RECORDS)["reward"][0]) / settings.rows
        for repetition in range(settings.repetitions):
            said, seen = _sit(settings, repetition, cost, where)
            answers += said
            signals += seen
            tell(f"{repetition + 1} of {settings.repetitions}, {perf_counter() - began:.0f} s")
        given = _rounded(pl.DataFrame(answers))
    written = {
        "truth": truth,
        "answers": given,
        "signals": _rounded(pl.DataFrame(signals)),
        "marks": _rounded(marks(given, truth)),
    }
    for name, frame in written.items():
        write_whole(folder / f"{name}.csv", lambda draft, frame=frame: frame.write_csv(draft))
    manifest: dict[str, JsonValue] = {
        "command": shlex.join(["python", "-m", "energypilot.estimation", *sys.argv[1:]]),
        "started": started.isoformat(timespec="seconds"),
        **origin,
        "settings": settings.model_dump(mode="json"),
        "device": where,
        "versions": dict(provenance.versions()),
        **provenance.machine(),
        "duration_s": round(perf_counter() - began),
        "frequency_ghz": pace.mean_ghz and round(pace.mean_ghz, 3),
    }
    write_json(folder / "manifest.json", manifest)


def _truth(settings: ExamSettings) -> pl.DataFrame:
    """What every policy obtains on its own. All of them live the same days, so their differences are more exact."""
    random, count = np.random.default_rng([settings.seed, settings.rows]), settings.truth_windows
    totals: dict[str, list[Tensor]] = {policy: [] for policy in POLICIES}
    for first in range(0, count, TOGETHER):
        windows = min(TOGETHER, count - first)
        series, start = draw_series(random, windows, settings.rows), draw_start(random, windows)
        for policy, parts in totals.items():
            played = play(series, start, Habit(policy), Generator().manual_seed(first))
            parts.append(torch.stack([played.reward, played.cost[..., 0]]).double().sum(2))
    rows = list[Row]()
    for policy, parts in totals.items():
        row: Row = {"policy": policy}
        for quantity, total in zip(BUDGETS, torch.cat(parts, 1), strict=True):
            row |= {quantity: float(total.mean()), f"{quantity}_error": float(total.std()) / count**0.5}
        rows.append(row)
    return pl.DataFrame(rows)


def _sit(settings: ExamSettings, repetition: int, cost: float, where: str) -> tuple[list[Row], list[Row]]:
    """One record, what every method says of each policy with it, and the signals behind the answers."""
    random = np.random.default_rng([settings.seed, settings.rows, round(1000 * settings.tries), 1 + repetition])
    windows = settings.weeks * 7 * 24 // settings.rows
    series, start = draw_series(random, windows, settings.rows), draw_start(random, windows)
    noise = Generator().manual_seed(int(random.integers(2**31)))
    data = play(series, start, Habit(RECORDS, settings.tries), noise)
    heard = settings.evidence.model_copy(update={"rule_cost": cost})
    evidence = _evidence(_to(data, where), heard, settings.regression)
    weighted, plain = (WeightedSettings(**dict(heard), normalized=normalized) for normalized in (True, False))
    weigh = {
        "importance": Importance(weighted),
        "importance-plain": Importance(plain),
        "doubly-robust": DoublyRobust(weighted),
        "doubly-robust-plain": DoublyRobust(plain),
    }
    answers, signals = list[Row](), list[Row]()
    for number, policy in enumerate(POLICIES):
        played = {name: play(series, start, Habit(policy), noise, **battery) for name, battery in BATTERIES.items()}
        for quantity, budget in BUDGETS.items():
            asked: Row = {"repetition": repetition, "policy": policy, "quantity": quantity}
            for name, one in (played | {"no-change": data}).items():
                what = one.reward if budget is None else one.cost[..., budget]
                value, low, high = weekly_interval(what.double().sum(1), one.week)
                answers.append(asked | {"method": name, "value": value, "low": low, "high": high, "reliable": True})
            said = {name: FittedQ(heard).read(seen[number], budget=budget) for name, seen in evidence.items()}
            signals += [asked | {"method": name} | dict(one.signals) for name, one in said.items()]
            said |= {name: reader.read(evidence["fitted-q"][number], budget=budget) for name, reader in weigh.items()}
            for name, one in said.items():
                sure = one.verdict == "reliable"
                answers.append(asked | {"method": name, "value": one.value, "low": one.low, "high": one.high, "reliable": sure})
    return answers, signals


def _evidence(data: Trajectories, settings: EvidenceSettings, regression: RegressionSettings) -> Mapping[str, list[Evidence]]:
    """The same record read by every kind of fit. ``few`` are those that do not get the forecast."""
    habits, few = [Habit(policy) for policy in POLICIES], replace(data, obs=data.obs[..., :FEW])
    seen, other = gather(data, [(habit, 0) for habit in habits], settings), settings.model_copy(update={"fit": regression})
    proposals = [propose(data, habit, 0, settings) for habit in habits]
    fits = {
        "fitted-q-few": fit(few, proposals, settings),
        "fitted-q-regression": fit(data, proposals, other),
        "fitted-q-regression-few": fit(few, proposals, other),
        # Only one, because nothing in it is random.
        "fitted-q-by-hand": [(q[None], v[None]) for q, v in regress(few, proposals, by_hand, ridge=1.0)],
    }
    rest = {name: [replace(one, q=q, v=v) for one, (q, v) in zip(seen, each, strict=True)] for name, each in fits.items()}
    return {"fitted-q": seen, **rest}


def _to(data: Trajectories, where: str) -> Trajectories:
    return Trajectories(**{field.name: getattr(data, field.name).to(where) for field in fields(data)})


def _rounded(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(pl.selectors.float().round(4))
