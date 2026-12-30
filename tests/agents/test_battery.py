"""PPO and SAC learn to use a battery in a few seconds. The long version is in tests/agents/learning.py."""

import pytest
import torch

from tests.agents.battery import Days, best_plan, exam, rule, score
from tests.agents.learning import learn


def test_the_best_plan_can_be_carried_out_and_pays_what_it_says() -> None:
    """The mark of 1 is not a bound that no battery reaches."""
    for drawn in exam().unbind(1)[:8]:
        plan, promised = best_plan(*(number.item() for number in drawn))
        day = Days(*drawn.view(3, 1, 1))

        paid = -sum(day.step(torch.tensor([[action]])).item() for action in plan)

        assert paid == pytest.approx(promised, abs=1e-4)


def test_the_marks_go_from_an_idle_battery_to_the_best_plan() -> None:
    assert score(lambda obs: 0 * obs[..., 0]) == [0.0]
    assert 0.5 < score(rule)[0] < 0.75
    assert score(lambda obs: 1 - 2 * (obs[..., 0] > 0).float())[0] < 0  # to charge and discharge all the time


@pytest.mark.parametrize("name", ["ppo", "sac"])
def test_it_learns_to_use_a_battery(name: str) -> None:
    """After 15,360 hours, PPO, and after 3,840, SAC. The rule that charges at noon stays at 0.6."""
    [mark] = learn(name, seeds=(0, 1), turns=20, every=20)

    assert min(mark.scores) > 0.65
