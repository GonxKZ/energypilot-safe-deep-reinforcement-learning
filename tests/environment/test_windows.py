"""The communities a policy learns from: where their windows begin and end, what they pay and who forgets what."""

from collections.abc import Iterator, Sequence
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest
import torch

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Order, View
from energypilot.contracts.safety import Alarm, Ruling, SafetyCase, SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.controllers.idle import Idle
from energypilot.environment.actions import Floor, Residual
from energypilot.environment.observation import Features, HomeObserver, ObservationSettings
from energypilot.environment.reference import Reference, play_reference
from energypilot.environment.statistics import fact_table
from energypilot.environment.types import Transition
from energypilot.environment.windows import EnvironmentSettings, Parts, WindowEnv, build_environment
from energypilot.forecasting.persistence import Persistence
from energypilot.outcomes.budgets import ServiceBudgets
from energypilot.outcomes.reward import MoneyReward, RewardSettings
from energypilot.safety.boxes import Boxes
from energypilot.simulation.episode import stack
from tests.contracts.banks import still_bank, with_series
from tests.contracts.compare import arrays_of, assert_same
from tests.contracts.pieces import community
from tests.environment.test_observation import plain


@pytest.fixture(scope="module")
def bank() -> ScenarioBank:
    """Three scenarios of four days and one of 20 hours, with labels."""
    bank = community(scenarios=4, homes=2, days=4)
    return replace(bank, groups=("easy", "easy", "hard", "short"), last_row=bank.last_row - [0, 0, 0, 76])


def environment(bank: ScenarioBank, seeds: Sequence[int] = (0,), parts: Parts | None = None, communities: int = 3) -> WindowEnv:
    """Windows of one day, and an observation without statistics, which nobody looks at here."""
    features, kinds = Features(ObservationSettings(), bank.devices.kind), bank.devices.kind
    parts = parts or Parts(codec=Floor(kinds), safety=Boxes())
    observer = HomeObserver(features, plain(features), parts.codec.units, table=fact_table(bank, Persistence(bank), features))
    return WindowEnv(bank, Persistence(bank), observer, parts, seeds=seeds, communities=communities, days=1)


def walk(env: WindowEnv, rows: int) -> Iterator[Transition]:
    """Proposals at random, the same ones for every network. Some of them go beyond what an action can say."""
    copies, homes = env.state.battery_kwh.shape
    generator = torch.Generator().manual_seed(0)
    shape = copies // env.networks, homes, len(env.codec.names)
    for _ in range(rows):
        yield env.step((2.4 * torch.rand(shape, generator=generator) - 1.2).repeat(env.networks, 1, 1))


def play(env: WindowEnv, rows: int) -> list[Transition]:
    return list(walk(env, rows))


def windows_of(steps: list[Transition], copy: int) -> list[list[Transition]]:
    """The windows that a community has played from beginning to end. The first one is always cut."""
    ends = [t for t, step in enumerate(steps) if step.cut[copy]]
    return [steps[begin + 1 : end + 1] for begin, end in pairwise(ends)]


def test_a_step_brings_everything_a_learner_needs(bank: ScenarioBank) -> None:
    env = environment(bank, seeds=(0, 1))
    before, proposal = env.state, torch.full((6, 2, 3), 0.3)

    step = env.step(proposal)

    assert step.before is before
    assert step.action is proposal
    assert torch.equal(step.active, env.observer.active(before))
    assert step.active.shape == (6, 2, 3)
    assert (step.reward.shape, step.cost.shape, step.cut.shape) == ((6, 2), (6, 2, 2), (6,))
    assert {x.dtype for x in (step.active, step.reward, step.cost, step.cut)} == {torch.float32}
    assert env.observer.encode(step.after).shape == (6, 2, 57)


def test_after_is_what_the_row_left_even_if_the_window_ends_there(bank: ScenarioBank) -> None:
    env = environment(bank)
    steps = play(env, 60)

    for step, following in pairwise(steps):
        flows, after, goes_on = step.record.flows, step.after, step.cut == 0
        assert np.array_equal(after.scenario.numpy(), flows.scenario)
        assert np.array_equal(after.row.numpy(), flows.row + 1)
        assert after.battery_kwh.numpy() == pytest.approx(flows.battery_kwh, rel=1e-6)
        assert after.net_kw.numpy() == pytest.approx(flows.net_kw, abs=1e-6)
        assert_same(after[goes_on], following.before[goes_on], "a community that goes on is moved")
        assert not torch.isclose(after.battery_kwh[~goes_on], following.before.battery_kwh[~goes_on]).any()
    assert sum(int(step.cut.sum()) for step in steps) >= 6


def test_a_window_is_a_day_of_one_scenario_or_the_whole_of_a_shorter_one(bank: ScenarioBank) -> None:
    steps = play(environment(bank, communities=8), 150)

    whole = [window for copy in range(8) for window in windows_of(steps, copy)]
    begins: set[int] = set()
    for copy in range(8):
        for window in windows_of(steps, copy):
            scenario = {int(step.before.scenario[copy]) for step in window}
            rows = [int(step.before.row[copy]) for step in window]
            (g,) = scenario
            assert rows == list(range(rows[0], rows[0] + (20 if g == 3 else 24)))
            assert bank.first_row[g] <= rows[0] <= rows[-1] < bank.last_row[g]
            begins.add(rows[0] % 24)
    assert len(whole) > 30
    assert len(begins) > 12  # at any hour


def test_a_window_lasts_the_same_when_the_rows_are_quarters_of_an_hour() -> None:
    steps = play(environment(community(scenarios=1, homes=1, days=2, step_minutes=15), communities=4), 200)

    lengths = {len(window) for copy in range(4) for window in windows_of(steps, copy)}

    assert lengths == {24 * 4}


def test_the_first_windows_do_not_end_together(bank: ScenarioBank) -> None:
    env = environment(bank, communities=16)

    first_end = np.argmax([step.cut.numpy() for step in play(env, 24)], 0)

    assert len(set(first_end.tolist())) > 8
    assert np.any([step.cut.numpy() for step in play(environment(bank, communities=16), 24)], 0).all()


def test_a_window_begins_with_any_energy_and_with_the_peak_of_the_usual_rule(bank: ScenarioBank) -> None:
    env = environment(bank, communities=8)
    starts = [(copy, window[0].before) for copy in range(8) for window in windows_of(play(env, 120), copy)]

    peaks = play_reference(bank, Persistence(bank)).flows.peak_before_kw
    charge: list[float] = []
    for copy, state in starts:
        g, row = int(state.scenario[copy]), int(state.row[copy])
        assert state.peak_kw[copy].numpy() == pytest.approx(peaks[row - bank.first_row[g], g], rel=1e-6)
        charge += (state.battery_kwh[copy] / 6.4).numpy().tolist()
    assert min(charge) >= 0.1 - 1e-6
    assert max(charge) <= 1.0
    assert np.histogram(charge, bins=4, range=(0.1, 1.0))[0].min() > 0.1 * len(charge)


def test_a_network_goes_through_the_same_alone_and_in_company(bank: ScenarioBank) -> None:
    alone, company, repeated = (play(environment(bank, seeds=seeds), 60) for seeds in ((5,), (3, 5, 9), (5, 5)))

    for one, three, twice in zip(alone, company, repeated, strict=True):
        assert_same(one.before, three.before[3:6], "another network changes where this one goes")
        assert_same(one.reward, three.reward[3:6].numpy(), "another network changes what this one earns")
        assert_same(twice.before[:3], twice.before[3:], "the same seed goes somewhere else")
    others = [not torch.equal(three.before.row[:3], three.before.row[3:6]) for three in company]
    assert sum(others) > 50  # another seed does go somewhere else


def test_beginning_again_with_the_same_seed_repeats_everything(bank: ScenarioBank) -> None:
    env = environment(bank)
    first = play(env, 40)

    env.begin((0,))
    second = play(env, 40)

    for one, other in zip(first, second, strict=True):
        assert_same(one.after, other.after, "the second time is not like the first one")
    env.begin()
    assert not torch.equal(env.state.row, first[0].before.row)
    with pytest.raises(ValueError, match="2 seeds for 1 networks"):
        env.begin((0, 1))


def test_focus_only_changes_the_windows_that_begin_afterwards(bank: ScenarioBank) -> None:
    env = environment(bank, communities=8)
    play(env, 30)
    halfway = env.state.scenario.clone()

    env.focus(["hard"])
    steps = play(env, 60)

    assert not (halfway == 2).all()
    for copy in range(8):
        end = next(t for t, step in enumerate(steps) if step.cut[copy])
        assert {int(step.before.scenario[copy]) for step in steps[: end + 1]} == {int(halfway[copy])}
        assert {int(step.before.scenario[copy]) for step in steps[end + 1 :]} == {2}
    with pytest.raises(ValueError, match="impossible"):
        env.focus(["hard", "impossible"])
    with pytest.raises(ValueError, match="no group"):
        env.focus([])


class Diary:
    """A layer, or a rule, that counts the rows since each community began."""

    name = "diary"
    causal = True
    needs_fallback = True
    alarms: tuple[Alarm, ...] = ()

    def __init__(self, copies: int) -> None:
        self.since = np.full(copies, -1)
        self.seeds: list[int] = []
        self._layer, self._rule = Boxes(), Idle()

    def reset(self, copies: Ints, seed: int = 0) -> None:
        self.since[copies] = 0
        self.seeds.append(seed)

    def rule(self, case: SafetyCase) -> Ruling:
        self.since += 1
        return self._layer.rule(case)

    def observe(self, record: StepRecord) -> None: ...

    def act(self, view: View) -> Order:
        self.since += 1
        return self._rule.act(view)


_layer: type[SafetyLayer] = Diary


def test_only_who_begins_again_forgets(bank: ScenarioBank) -> None:
    layer, spare, corrected = Diary(4), Diary(4), Diary(4)
    parts = Parts(codec=Residual(bank.devices.kind, corrected), safety=layer, fallback=spare)
    env = environment(bank, parts=parts, communities=4)
    since = np.zeros(4, np.int64)

    for step in walk(env, 70):
        since = np.where(step.cut.numpy() > 0, 0, since + 1)
        for remembers in (layer, spare, corrected):
            assert remembers.since.tolist() == since.tolist()
    assert len(set(spare.seeds)) > 5  # a rule that draws something does not repeat it in every window


@pytest.mark.parametrize("negative", [False, True])
def test_the_rewards_are_those_of_the_models_over_the_trace(bank: ScenarioBank, negative: bool) -> None:
    """Also with prices under zero, when buying pays and selling costs."""
    if negative:
        bank = with_series(bank, buy=bank.series.buy - 0.3, sell=bank.series.sell - 0.35)
    env = environment(bank)
    steps = play(env, 40)
    trace = stack([step.record for step in steps])

    money = MoneyReward().terms(trace, bank).total() / env.reference.scale[trace.flows.scenario][..., None]
    spent = ServiceBudgets().costs(trace)

    assert (trace.flows.buy < 0).any() == negative
    assert torch.stack([step.reward for step in steps]).numpy() == pytest.approx(money, rel=1e-5, abs=1e-6)
    assert torch.stack([step.cost for step in steps]).numpy() == pytest.approx(spent, rel=1e-5, abs=1e-6)
    assert np.abs(money).max() > 0.1
    assert spent.max() > 0.1


@pytest.mark.parametrize("step_hours", [1.0, 0.25])
def test_the_scale_is_what_the_usual_rule_pays_in_an_hour(step_hours: float) -> None:
    """Homes that consume 2, 1 and 0.01 kW at 0.25 the kWh, and a last one that sells 1 kW at 0.1."""
    demand = np.array([2.0, 1.0, 0.01, 0.0])[:, None, None]
    sun = np.array([0.0, 0.0, 0.0, 1.0])[:, None, None]
    bank = with_series(still_bank(scenarios=4, step_hours=step_hours), load_kw=demand, pv_kw=sun, sell=0.1)
    bank = replace(bank, batteries=replace(bank.batteries, capacity_kwh=np.zeros((4, 1)), start_kwh=np.zeros((4, 1))))

    scale = Reference.of(play_reference(bank, Persistence(bank)), bank).scale

    least = (0.25 + 0.1) / 2 / 10  # the median of 0.5, 0.25, 0.0025 and 0.1
    assert scale == pytest.approx([0.5, 0.25, least, least])
    nobody_pays = with_series(bank, buy=0.0, sell=0.0)
    assert Reference.of(play_reference(nobody_pays, Persistence(bank)), nobody_pays).scale.tolist() == [1.0] * 4


def test_a_proposal_out_of_range_counts_as_its_end_and_stays_written_as_it_was(bank: ScenarioBank) -> None:
    beyond, end = (environment(bank) for _ in range(2))

    one, other = beyond.step(torch.full((3, 2, 3), 7.0)), end.step(torch.full((3, 2, 3), 1.0))

    assert (one.action == 7.0).all()
    for path, array in arrays_of(one.record).items():
        assert np.array_equal(array, arrays_of(other.record)[path], equal_nan=True), path


def test_a_proposal_that_is_not_a_number_stops_everything(bank: ScenarioBank) -> None:
    proposal = torch.zeros((3, 2, 3))
    proposal[1, 0, 2] = torch.nan

    with pytest.raises(ValueError, match="not a number"):
        environment(bank).step(proposal)


@pytest.mark.parametrize("form", ["floor", "band", "power", "residual"])
def test_every_form_and_variant_can_be_asked_for_in_a_file(form: str) -> None:
    raw = {
        "days": 1,
        "communities": 2,
        "action": {"form": form, "rule": {"name": "self-consumption", "settings": {"charge": "flat-out"}}},
        "observation": {"history": True, "community": False},
        "reward": {"carbon_price": 0.5},
        "safety": {"name": "boxes"},
        "fallback": {"name": "idle"},
    }
    bank = community(scenarios=2, homes=2, days=2)

    env = build_environment(EnvironmentSettings.from_raw(raw), bank, Persistence(bank), seeds=(1, 2))
    steps = play(env, 30)
    obs, trace = env.observer.encode(env.state), stack([step.record for step in steps])

    assert env.codec.name.startswith(form)
    assert obs.shape == (4, 2, 57 - 3 + 48)
    assert obs.abs().max() < 20
    assert torch.stack([step.cut for step in steps]).any(0).all()  # windows of a day
    money = MoneyReward(RewardSettings(carbon_price=0.5)).terms(trace, bank)
    assert np.abs(money.carbon).max() > 0.1  # with the usual price it is zero, so the rewards would be others
    assert torch.stack([step.reward for step in steps]).numpy() == pytest.approx(
        money.total() / env.reference.scale[trace.flows.scenario][..., None], rel=1e-5, abs=1e-6
    )


def test_the_statistics_of_another_bank_can_be_used(bank: ScenarioBank) -> None:
    settings = EnvironmentSettings(days=1, communities=2)
    learned = build_environment(settings, bank, Persistence(bank), seeds=(0,)).observer
    assert isinstance(learned, HomeObserver)
    another = community(scenarios=2, homes=2, days=2, seed=9)

    env = build_environment(settings, another, Persistence(another), seeds=(0,), scales=learned.scales)

    assert isinstance(env.observer, HomeObserver)
    assert env.observer.scales is learned.scales
