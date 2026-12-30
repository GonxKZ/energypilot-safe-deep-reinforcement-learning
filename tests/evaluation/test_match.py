"""The same scenarios for everybody, in groups that fit in memory and in as many processes as there are."""

import os
import tracemalloc
from dataclasses import replace
from importlib import import_module
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from energypilot.evaluation.match import evaluate, match, solve
from energypilot.provenance import memory_mb
from energypilot.registry import Choice
from tests.conftest import Offer
from tests.contracts.doubles import Replay
from tests.contracts.pieces import community
from tests.evaluation.players import MEMBERS, REPLAY, candidate

FLAT_OUT = candidate("self-consumption", method="flat out", settings={"charge": "flat-out"})


def told(scores: pl.DataFrame, method: str, metric: str = "cost") -> list[float]:
    return scores.filter(method=method, metric=metric)["value"].to_list()


def test_the_groups_and_the_processes_do_not_change_a_digit() -> None:
    bank = community(scenarios=9)
    plan = candidate("replay", oracle=True)
    plans = {"replay": Replay().solve(bank)}
    everybody = [candidate("idle"), FLAT_OUT, plan]

    alone = evaluate(bank, everybody, plans=plans)

    assert alone["method"].unique(maintain_order=True).to_list() == ["idle", "flat out", "replay"]
    assert alone.filter(method="idle", metric="cost")["scenario"].to_list() == list(bank.ids)
    assert_frame_equal(evaluate(bank, everybody, plans=plans, copies=4), alone, check_exact=True)
    assert_frame_equal(evaluate(bank, everybody, plans=plans, copies=4, processes=4), alone, check_exact=True)


def test_each_label_has_the_cost_of_its_network_together_or_alone(offer: Offer) -> None:
    offer("controllers", "members.py", MEMBERS)
    bank = community(scenarios=5)
    daring = {3: 0.0, 5: 1.0, 9: 2.5}

    def play(*seeds: int, copies: int) -> pl.DataFrame:
        networks = {"daring_kw": [daring[seed] for seed in seeds]}
        return evaluate(bank, [candidate("members", settings=networks, seeds=seeds)], copies=copies)

    together = play(3, 5, 9, copies=64)

    assert_frame_equal(play(3, 5, 9, copies=6), together, check_exact=True)
    assert_frame_equal(pl.concat([play(seed, copies=64) for seed in daring]), together, check_exact=True)
    means = together.filter(metric="cost").group_by("seed").agg(pl.col("value").mean())
    assert means["value"].n_unique() == 3  # if the labels were mixed up, some of them would be alike


@pytest.mark.parametrize(
    ("seeds", "copies", "groups"),
    [
        (1, 4, [4, 4, 2]),
        (3, 8, [6, 6, 6, 6, 6]),
        (3, 2, [3] * 10),  # never less than a scenario, and it needs a copy for each network
        (2, 64, [20]),
    ],
)
def test_the_copies_limit_how_much_is_played_at_once(offer: Offer, seeds: int, copies: int, groups: list[int]) -> None:
    offer("controllers", "members.py", MEMBERS)
    networks = {"daring_kw": [1.0] * seeds}

    evaluate(community(scenarios=10, days=1), [candidate("members", settings=networks, seeds=tuple(range(seeds)))], copies=copies)

    played = import_module("energypilot.controllers.members").COPIES
    assert played == groups


def test_fewer_copies_take_less_memory() -> None:
    bank = community(scenarios=16, days=14)

    def most_mb(copies: int) -> float:
        tracemalloc.start()
        evaluate(bank, [candidate("idle")], copies=copies)
        most = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return most / 1e6

    most_mb(16)  # the first time, numba loads what it had compiled
    few, all_of_them = most_mb(2), most_mb(16)

    assert few < all_of_them / 2, (few, all_of_them)


def test_each_process_tells_its_own_memory() -> None:
    ballast = b"x" * (400 * 2**20)  # only this process has it

    most = match(community(scenarios=2, days=1), [candidate("idle")], processes=2, copies=1).largest_process_mb

    mine = memory_mb()
    assert ballast
    assert most is not None
    assert mine is not None
    assert 50 < most < mine - 200


def test_a_bound_follows_the_plan_of_its_oracle(offer: Offer) -> None:
    offer("oracles", "replay.py", REPLAY)
    bank = community(scenarios=4)

    scores = evaluate(bank, [candidate("idle"), candidate("self-consumption"), candidate("replay", oracle=True)], copies=3)

    assert told(scores, "replay") == pytest.approx(told(scores, "self-consumption"), rel=0.02)  # the rule that the plan repeats
    assert told(scores, "replay") != pytest.approx(told(scores, "idle"), rel=0.02)


def test_every_plan_is_made_once(offer: Offer) -> None:
    offer(
        "oracles",
        "replay.py",
        REPLAY + "TIMES = []\nReplay.solve = lambda *_, solve=Replay.solve: TIMES.append(1) or solve(*_)\n",
    )
    bank = community(scenarios=4, days=1)

    plans = solve(bank, [candidate("idle"), candidate("replay", oracle=True)])

    assert list(plans) == ["replay"]
    assert import_module("energypilot.oracles.replay").TIMES == [1]


def test_every_candidate_has_its_own_forecast_layer_and_fallback(offer: Offer) -> None:
    offer(
        "safety",
        "timid.py",
        """
from dataclasses import replace
from energypilot.contracts.safety import Alarm
from energypilot.registry import Component, Settings
from energypilot.safety.boxes import Boxes

class Timid(Boxes):
    \"\"\"Only the fallback decides, and it complains once a day of the first copy.\"\"\"

    needs_fallback = True

    def __init__(self):
        self._alarms = []

    @property
    def alarms(self):
        return self._alarms

    def rule(self, case):
        if case.view.hour_of_day[0] == 0:
            self._alarms.append(Alarm(signal="clock", copy=0, row=0, value=0.0, threshold=0.0, effect="count"))
        return super().rule(replace(case, requested_kw=case.fallback_kw))

COMPONENT = Component("timid", Settings, lambda _: Timid())
""",
    )
    offer(
        "forecasting",
        "spy.py",
        """
from energypilot.forecasting.persistence import COMPONENT as USUAL
from energypilot.registry import Component, Settings

ASKED = []

def build(_):
    ASKED.append(1)
    return USUAL.make({})

COMPONENT = Component("spy", Settings, build)
""",
    )
    bank = community(scenarios=2, days=14)
    timid = candidate(
        "self-consumption",
        method="timid",
        safety=Choice(name="timid"),
        fallback=Choice(name="idle"),
        forecaster=Choice(name="spy"),
    )

    scores = evaluate(bank, [candidate("idle"), candidate("self-consumption"), timid])

    assert told(scores, "timid") == pytest.approx(told(scores, "idle"))
    assert told(scores, "timid") != pytest.approx(told(scores, "self-consumption"))
    assert told(scores, "timid", "alarms") == [7.0, 0.0]  # a week
    assert told(scores, "idle", "alarms") == [0.0, 0.0]
    assert import_module("energypilot.forecasting.spy").ASKED == [1]


def test_the_seed_reaches_the_control(offer: Offer) -> None:
    offer("controllers", "members.py", MEMBERS.replace("COPIES.append(copies.size)", "COPIES.append(seed)"))

    evaluate(community(scenarios=1, days=1), [candidate("members", settings={"daring_kw": [1.0]})], seed=11)

    assert import_module("energypilot.controllers.members").COPIES == [11]


def test_two_candidates_cannot_have_the_same_name() -> None:
    with pytest.raises(ValueError, match="'idle' is the name of two candidates"):
        evaluate(community(scenarios=1, days=1), [candidate("idle"), candidate("self-consumption", method="idle")])


class Deadly:
    """Whoever opens this parcel dies, as if the system had run out of memory."""

    def __reduce__(self) -> tuple[Any, tuple[int]]:
        return os._exit, (9,)


def test_a_process_that_dies_is_told_in_plain_words() -> None:
    bank: Any = replace(community(scenarios=1, days=1), faults=Deadly())  # pyright: ignore[reportArgumentType]

    with pytest.raises(ChildProcessError, match="fewer copies or fewer processes"):
        evaluate(bank, [candidate("idle")], processes=2)


def test_a_mistake_in_another_process_arrives_whole() -> None:
    lost = candidate("idle", forecaster=Choice(name="crystal-ball"))

    with pytest.raises(ValueError, match="no component called 'crystal-ball'"):
        evaluate(community(scenarios=1, days=1), [lost], processes=2)


def test_the_week_of_example_tells_a_home_row_by_row() -> None:
    bank = community(scenarios=2, days=9)
    bank.batteries.capacity_kwh[0, 0] = 0.0  # so the first home would be a poor example

    week = match(bank, [candidate("idle"), FLAT_OUT], copies=1).week

    assert week["method"].unique(maintain_order=True).to_list() == ["idle", "flat out"]
    assert week.height == 2 * 168
    assert week["scenario"].unique().to_list() == [bank.ids[0]]
    assert week["home"].unique().to_list() == [bank.homes[0][1]]
    mine, first = week.filter(method="flat out"), int(bank.first_row[0])
    rows = slice(first, first + 168)
    series = bank.series
    assert mine["load_kw"].to_list() == series.load_kw[0, rows, 1].tolist()
    assert mine["pv_kw"].to_list() == series.pv_kw[0, rows, 1].tolist()
    assert mine["buy"].to_list() == series.buy[0, rows].tolist()
    assert mine["hour_of_day"].to_list() == series.hour_of_day[0, rows].tolist()
    assert mine["day_of_week"].to_list() == series.day_of_week[0, rows].tolist()
    parts = mine["load_kw"] - mine["pv_kw"] + mine["battery_kw"] + mine["car_kw"] + mine["appliance_kw"]
    np.testing.assert_allclose(parts.to_numpy(), mine["net_kw"].to_numpy(), atol=1e-9)
    assert mine["peak_kw"].to_list() == mine["net_kw"].cum_max().clip(0.0).to_list()
    assert (mine["community_kw"].max(), mine["community_kw"].min()) != (mine["net_kw"].max(), mine["net_kw"].min())
    assert mine["car_kw"].max() == pytest.approx(7.4)
    assert mine["battery_kwh"].n_unique() > 10


def test_the_week_of_example_is_as_long_as_the_scenario_if_that_is_less() -> None:
    week = match(community(scenarios=1, days=2, home_import_kw=None), [candidate("idle")]).week

    assert week.height == 48
    assert week["home_import_kw"].null_count() == 48  # there is no limit, and infinity is not something to draw
