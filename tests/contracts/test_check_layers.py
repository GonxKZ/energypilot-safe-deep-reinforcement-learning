"""The check of the safety layers catches the ones that let something through, meddle or mix the copies."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.safety import Ruling, SafetyCase
from energypilot.safety.boxes import Boxes, excess_kw
from energypilot.simulation.episode import run_episodes
from tests.contracts.check_layers import Swing, check_layer, narrow_community
from tests.contracts.pieces import simulate


def test_the_layer_that_is_checked_has_work_in_most_rows() -> None:
    done = run_episodes(simulate(narrow_community()), Swing(), Boxes())

    assert (done.ruling.residual_kw > 0).mean() > 0.5


UNTRUE: list[tuple[Callable[[SafetyCase, Ruling], Ruling], str]] = [
    (lambda case, ruling: replace(ruling, power_kw=ruling.power_kw * np.nan), "a power that is not finite"),
    (lambda case, ruling: replace(ruling, power_kw=case.requested_kw), "than it can"),
    (lambda case, ruling: replace(ruling, distance_kw=ruling.distance_kw + 1), "is not the distance to the request"),
    (lambda case, ruling: replace(ruling, residual_kw=0 * ruling.residual_kw), "residual_kw does not tell"),
    (lambda case, ruling: replace(ruling, residual_kw=-1 - ruling.residual_kw), "residual_kw is negative"),
    (lambda case, ruling: replace(ruling, replaced=~ruling.replaced), "a fallback that nobody gave has decided"),
]


@pytest.mark.parametrize(("change", "message"), UNTRUE)
def test_a_ruling_that_is_not_true_is_caught(change: Callable[[SafetyCase, Ruling], Ruling], message: str) -> None:
    class Odd(Boxes):
        def rule(self, case: SafetyCase) -> Ruling:
            return change(case, super().rule(case))

    with pytest.raises(AssertionError, match=message):
        check_layer(Odd())


def honest(case: SafetyCase, power: Floats) -> Ruling:
    """The ruling that belongs to a power, whoever chose it."""
    return Ruling(
        power_kw=power,
        distance_kw=np.sqrt(((power - case.requested_kw) ** 2).sum((1, 2))),
        residual_kw=excess_kw(power, case.limits),
        replaced=np.zeros(power.shape[0], np.bool_),
    )


def test_a_layer_that_changes_what_already_fits_is_caught() -> None:
    class Shy(Boxes):
        def rule(self, case: SafetyCase) -> Ruling:
            return honest(case, 0.9 * super().rule(case).power_kw)

    with pytest.raises(AssertionError, match="a request that fits everywhere is changed"):
        check_layer(Shy())


FORGETS: list[tuple[Callable[[Ints, Ints], object], str]] = [
    (lambda rows, copies: rows.fill(0), "a copy changes because another one begins again"),
    (lambda rows, copies: None, "a copy that begins again remembers something"),
]


@pytest.mark.parametrize(("forget", "message"), FORGETS)
def test_a_memory_that_is_shared_or_never_erased_is_caught(forget: Callable[[Ints, Ints], object], message: str) -> None:
    class Nervous(Boxes):
        """Until a copy has lived three rows, it stops everything in it if a limit is exceeded."""

        def __init__(self) -> None:
            self._rows = np.zeros(0, np.int64)

        def reset(self, copies: Ints) -> None:
            if copies.max() >= self._rows.size:
                self._rows = np.zeros(copies.max() + 1, np.int64)
            forget(self._rows, copies)

        def rule(self, case: SafetyCase) -> Ruling:
            lived, ruling = self._rows[: case.view.row.size], super().rule(case)
            lived += 1
            stops = (lived <= 3) & (ruling.residual_kw > 0)
            return honest(case, np.where(stops[:, None, None], 0.0, ruling.power_kw))

    with pytest.raises(AssertionError, match=message):
        check_layer(Nervous())
