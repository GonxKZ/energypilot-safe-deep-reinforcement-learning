"""What every estimator reads in the same evidence, and when all of them refuse to answer."""

import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from math import isnan

import pytest
import torch
from torch import Generator

from energypilot.contracts.learning import Policy, Trajectories
from energypilot.estimation._evidence import Evidence
from energypilot.estimation._reading import EvidenceSettings, FromEvidence
from energypilot.estimation._weights import log_ratios
from energypilot.estimation.doubly_robust import DoublyRobust
from energypilot.estimation.fitted_q import FittedQ
from energypilot.estimation.importance import Importance, WeightedSettings
from energypilot.estimation.types import Estimate
from tests.estimation.problems import (
    EAGER,
    ROWS_IN_ONE,
    UPS,
    VALUE,
    Choices,
    Normal,
    every_window,
    noise,
    some_windows,
    without_the_second_step_up,
)

SETTINGS = WeightedSettings()
EVERYBODY: Sequence[FromEvidence] = (FittedQ(EvidenceSettings()), Importance(SETTINGS), DoublyRobust(SETTINGS))
WITH_WEIGHTS = EVERYBODY[1:]


def evidence(data: Trajectories, policy: Policy, fits: Sequence[float] = (0.0,), outside: float = 0.0) -> Evidence:
    """Every fit says the same of any window and quantity: what is in ``fits`` when it starts and nothing afterwards."""
    said = torch.zeros(len(fits), *data.reward.shape, 1 + data.cost.shape[-1], dtype=torch.float64)
    said[:, :, 0] = torch.tensor(fits)[:, None, None]
    ratios = log_ratios(data, policy, 0)
    return Evidence(data=data, log_ratio=ratios, outside=outside, distance=1.0, q=torch.zeros_like(said), v=said)


def told(estimate: Estimate) -> str:
    return "; ".join(estimate.reasons)


def day(center: float = 0.0, windows: int = 400) -> Evidence:
    """A day of five numbers, for a policy that proposes ``center`` deviations away from the record."""
    data = noise(windows, 24, 0.05, active=torch.ones(5))
    return evidence(data, Normal((center * 0.05,) * 5, 0.05))


def test_the_value_is_what_the_fits_expect_at_the_start_on_average() -> None:
    data = replace(every_window(), week=torch.arange(1024) % 3)
    seen = evidence(data, Choices(EAGER), fits=(1.0, 1.1))
    seen.v[:, data.week == 2, 0] += 0.3

    said = FittedQ(EvidenceSettings()).read(seen)

    # Two weeks say 1.05 and the third 1.35. The t of two degrees of freedom leaves 2.5 % above 4.302653.
    half = 4.302653 * 0.3 / 3
    assert (said.value, said.low, said.high) == pytest.approx((1.15, 1.15 - half, 1.15 + half))


@pytest.mark.parametrize("normalized", [False, True])
def test_the_weights_are_applied_to_the_reward_and_to_each_budget(*, normalized: bool) -> None:
    seen = evidence(every_window(), Choices(EAGER), fits=(0.7, 0.2))
    settings = WeightedSettings(normalized=normalized)

    for estimator in (Importance(settings), DoublyRobust(settings)):
        # The guess of the fits is wrong. With the true density it does not matter, once its Q is as wrong as its V.
        seen.q[:] = seen.v
        assert estimator.read(seen).value == pytest.approx(VALUE)
        assert estimator.read(seen, budget=0).value == pytest.approx(UPS)
        assert estimator.read(seen, budget=1).value == pytest.approx(ROWS_IN_ONE)


def test_without_normalizing_the_weights_are_left_as_they_are() -> None:
    data = some_windows(Generator().manual_seed(0), weeks=2, each=5)
    seen = evidence(data, Choices(EAGER), fits=(0.7,))
    weight = seen.log_ratio.cumsum(1).exp()

    # The fits expect 0.7 at the start and nothing afterwards. Only one of the two listens to them.
    for estimator, guess in ((Importance, 0.0), (DoublyRobust, 0.7)):
        plain, normalized = (estimator(WeightedSettings(normalized=choice)).read(seen).value for choice in (False, True))
        assert plain == pytest.approx(guess + float((weight * data.reward).sum(1).mean()))
        assert normalized == pytest.approx(guess + float((weight / weight.mean(0) * data.reward).sum(1).mean()))


@pytest.mark.parametrize("budget", [-1, 2])
def test_a_budget_that_the_record_does_not_count_is_an_error(budget: int) -> None:
    for estimator in EVERYBODY:
        with pytest.raises(ValueError, match="2 budgets"):
            estimator.read(evidence(every_window(), Choices(EAGER)), budget=budget)


def test_the_same_policy_is_answered_with_all_its_signals() -> None:
    for estimator in EVERYBODY:
        said = estimator.read(day())

        assert (said.verdict, said.reasons) == ("reliable", ())
        assert said.signals == {
            "effective_sample": pytest.approx(400),
            "outside": 0.0,
            "distance": 1.0,
            "disagreement": 0.0,
        }


def test_with_fewer_than_30_effective_windows_the_weights_are_not_used() -> None:
    near, far = day(center=0.1), day(center=0.2)  # 400 windows fall to about 120 and to about 3

    for estimator in WITH_WEIGHTS:
        assert estimator.read(near).verdict == "reliable"
        said = estimator.read(far)
        assert said.signals["effective_sample"] < 30
        assert said.verdict == "no reliable estimate"
        assert "effective windows" in told(said)
    assert FittedQ(EvidenceSettings()).read(far).verdict == "reliable"  # it does not weigh anything


def test_when_no_window_does_the_same_the_importance_has_nothing_to_say() -> None:
    seen = evidence(without_the_second_step_up(), Choices((1.0, 1.0)))

    weighted, doubly = (estimator.read(seen) for estimator in WITH_WEIGHTS)
    plain = Importance(WeightedSettings(normalized=False)).read(seen)

    assert isnan(weighted.value)
    assert not isnan(doubly.value)  # the fits still have an opinion
    assert plain.value == pytest.approx(3 * 0.5 - 2)  # the first row, and the rest counts as nothing
    for said in (weighted, doubly, plain):
        assert said.signals["effective_sample"] == 0
        assert said.verdict == "no reliable estimate"


def test_with_more_than_a_tenth_outside_the_record_nobody_answers() -> None:
    for estimator in EVERYBODY:
        assert estimator.read(replace(day(), outside=0.09)).verdict == "reliable"
        said = estimator.read(replace(day(), outside=0.11))
        assert said.verdict == "no reliable estimate"
        assert "outside" in told(said)


def test_when_the_fits_disagree_by_more_than_a_twentieth_of_what_the_rule_costs_nobody_answers() -> None:
    data = noise(400, 24, 0.05, active=torch.ones(1))  # the reward is in units of what the rule costs in a row: 24 a day
    same = Normal((0.0,), 0.05)

    for estimator in EVERYBODY:
        assert estimator.read(evidence(data, same, fits=(0.5, 0.0, 1.1, 0.2, 0.3))).verdict == "reliable"
        said = estimator.read(evidence(data, same, fits=(0.5, 0.0, 1.3, 0.2, 0.3)))
        assert said.signals["disagreement"] == pytest.approx(1.3 / 24)
        assert said.verdict == "no reliable estimate"
        assert "disagree" in told(said)


def test_the_fits_of_a_budget_are_compared_with_what_the_record_spent() -> None:
    seen = evidence(every_window(), Choices(EAGER), fits=(1.5, 1.56))  # it went up 1.5 times on average

    assert EVERYBODY[0].read(seen, budget=0).signals["disagreement"] == pytest.approx(0.04)


def test_of_what_the_record_never_spends_only_nothing_can_be_expected() -> None:
    data = replace(every_window(), cost=torch.zeros(1024, 3, 1))
    nothing, something = (evidence(data, Choices(EAGER), fits=fits) for fits in ((0.0, 0.0), (0.0, 0.0001)))

    assert EVERYBODY[0].read(nothing, budget=0).verdict == "reliable"
    assert EVERYBODY[0].read(something, budget=0).verdict == "no reliable estimate"


def test_every_reason_is_told() -> None:
    seen = replace(day(center=0.2), outside=0.5)
    seen = replace(seen, v=torch.cat([seen.v, seen.v + 2]), q=torch.cat([seen.q, seen.q]))

    assert len(DoublyRobust(SETTINGS).read(seen).reasons) == 3


def test_a_fit_beyond_what_any_window_can_give_is_left_out_and_told() -> None:
    data = every_window()  # no row gives more than 3, so no window gives more than 9. A fourth row is the margin
    policy = Choices(EAGER)

    everybody = FittedQ(EvidenceSettings()).read(evidence(data, policy, fits=(-11.9, 11.9)))
    of_the_recorded = evidence(data, policy, fits=(1.0, 1.0))
    of_the_recorded.q[0, 5, 2] = 6.1  # in the last row, twice the largest one is the most
    said = FittedQ(EvidenceSettings()).read(evidence(data, policy, fits=(1.0, 1.0, 12.1)))
    nobody = FittedQ(EvidenceSettings()).read(evidence(data, policy, fits=(-12.1, float("nan"))))

    assert "fits expect" not in told(everybody)
    assert (said.value, said.verdict) == (pytest.approx(1.0), "no reliable estimate")
    assert "1 of the 3 fits" in told(said)
    assert "1 of the 2 fits" in told(FittedQ(EvidenceSettings()).read(of_the_recorded))
    assert isnan(nobody.value)
    assert nobody.verdict == "no reliable estimate"


def test_without_the_density_of_the_record_nobody_knows_how_far_the_policy_goes() -> None:
    known = day()
    seen = replace(known, log_ratio=torch.full_like(known.log_ratio, torch.nan), outside=float("nan"))

    fitted, weighted, _ = (estimator.read(seen) for estimator in EVERYBODY)

    assert (fitted.value, fitted.verdict) == (0.0, "no reliable estimate")
    assert isnan(weighted.value)
    for said in (fitted, weighted):
        assert "density" in told(said)


def test_importing_the_estimators_does_not_load_pytorch() -> None:
    """The list of components has to open at once, also where PyTorch is not installed."""
    code = "import sys, energypilot.registry as r; print(*r.discover('energypilot.estimation'), 'torch' in sys.modules)"

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    *names, loaded = done.stdout.split()
    assert {estimator.name for estimator in EVERYBODY} <= set(names)
    assert loaded == "False"
