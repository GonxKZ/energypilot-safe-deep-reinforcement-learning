"""What the five algorithms have in common. The contract checks another part, in tests/contracts/check_learning.py."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file  # pyright: ignore[reportUnknownVariableType]
from torch import Tensor

from energypilot.contracts.learning import Batch
from energypilot.registry import discover
from tests.agents.lessons import CPU, SMALL, build, gap, shaped, teach, weights, without_costs

SEEDS = (3, 40, 5, 60)
every_algorithm = pytest.mark.parametrize("name", list(SMALL))


def rate(name: str, value: Any) -> dict[str, Any]:
    """The setting that says how fast the policy of an algorithm learns."""
    return {"learning_rate" if name in ("ppo", "cloning") else "actor_rate": value}


def test_naming_them_does_not_load_pytorch() -> None:
    """Whoever installs only the program does not have it, and ``energypilot components`` has to work there too."""
    ask = "import sys; from energypilot.registry import discover; print(*discover('energypilot.agents'), 'torch' in sys.modules)"

    done = subprocess.run([sys.executable, "-c", ask], capture_output=True, text=True, timeout=120, check=True)

    *names, loaded = done.stdout.split()
    assert {"ppo", "sac", "cloning", "iql", "cql"} <= set(names)
    assert loaded == "False"


@every_algorithm
def test_the_first_network_learns_the_same_alone_and_in_company(name: str) -> None:
    alone, together = (build(name, shaped(len(seeds), budgets=1), seeds) for seeds in (SEEDS[:1], SEEDS))
    start = weights(alone)

    for learner, seeds in ((alone, SEEDS[:1]), (together, SEEDS)):
        learner.set_multipliers(torch.tensor([[0.5], [0.0], [3.0], [10.0]])[: len(seeds)])
        teach(learner, seeds, range(40))

    assert gap(weights(alone), weights(together)) < 1e-6
    assert gap(start, weights(alone)) > 1e-3


@every_algorithm
def test_stopping_halfway_changes_nothing(name: str, tmp_path: Path) -> None:
    """The state goes through a file and into a learner that had learned something else."""
    shape = shaped(4, budgets=1)
    whole, first, second = build(name, shape, SEEDS), build(name, shape, SEEDS), build(name, shape, (7, 8, 9, 10))
    prices = torch.tensor([[0.5], [0.0], [3.0], [10.0]])
    for learner in (whole, first):
        learner.set_multipliers(prices)
        teach(learner, SEEDS, range(5))
    teach(second, SEEDS, range(20, 23))

    save_file(first.state(), tmp_path / "state.safetensors")
    second.load_state(load_file(tmp_path / "state.safetensors"))
    for learner in (whole, second):
        teach(learner, SEEDS, range(5, 10))

    expected, found = whole.state(), second.state()
    assert expected.keys() == found.keys()
    assert any(key.startswith("adam.") and key.endswith(".exp_avg_sq") for key in expected)
    for key, value in expected.items():
        assert torch.equal(value, found[key]), key


@every_algorithm
def test_a_state_of_another_shape_is_refused_whole(name: str) -> None:
    learner, larger = build(name, shaped(2), (1, 2)), build(name, shaped(2, actions=3), (1, 2))
    before = learner.state()

    with pytest.raises(ValueError, match=r"policy\.\S+ has the shape \(2, .* and here it is \(2, "):
        learner.load_state(larger.state())
    with pytest.raises(ValueError, match="the state has no adam"):
        learner.load_state({key: value for key, value in before.items() if not key.startswith("adam.")})
    with pytest.raises(ValueError, match="the state has something else: odd"):
        learner.load_state(before | {"odd": torch.zeros(1)})

    for key, value in learner.state().items():
        assert torch.equal(value, before[key])


@every_algorithm
def test_an_action_without_effect_teaches_nothing(name: str) -> None:
    """Two learners see the same, except for the numbers that had no effect."""
    one, other = (build(name, shaped(2), (1, 2)) for _ in range(2))

    def scrambled(lesson: Any) -> Any:
        action = torch.where(lesson.active > 0, lesson.action, -0.9 * lesson.action + 0.05)
        assert not torch.equal(action, lesson.action)
        return replace(lesson, action=action)

    teach(one, (1, 2), range(5))
    teach(other, (1, 2), range(5), scrambled)

    assert gap(one.state(), other.state()) == 0.0


@every_algorithm
def test_a_policy_whose_actions_never_have_effect_does_not_move(name: str) -> None:
    learner = build(name, shaped(2), (1, 2))
    before = weights(learner, "policy.")

    def idle(lesson: Any) -> Any:
        none = torch.zeros_like(lesson.active)
        changes: dict[str, Tensor] = {"active": none}
        changes |= {"next_active": none} if isinstance(lesson, Batch) else {"log_prob": torch.zeros_like(lesson.log_prob)}
        return replace(lesson, **changes)

    told = teach(learner, (1, 2), range(5), idle)

    assert gap(before, weights(learner, "policy.")) == 0.0
    assert all(value.isfinite().all() for value in told.values())


@every_algorithm
def test_with_prices_of_zero_it_is_the_algorithm_without_costs(name: str) -> None:
    costly, usual = build(name, shaped(2, budgets=2), (1, 2)), build(name, shaped(2), (1, 2))

    teach(costly, (1, 2), range(10))
    teach(usual, (1, 2), range(10), without_costs)

    assert gap(weights(usual), {key: value for key, value in weights(costly).items() if key in weights(usual)}) == 0.0


@every_algorithm
def test_each_network_can_have_its_own_settings(name: str) -> None:
    """The second network of a pair with two rates does the same as the second of a pair that shares its rate."""
    mixed, even = (build(name, shaped(2), (1, 2), **rate(name, value)) for value in ([1e-4, 2e-3], 2e-3))

    for learner in (mixed, even):
        teach(learner, (1, 2), range(10))

    one, other = weights(mixed, "policy."), weights(even, "policy.")
    assert max(float((one[key][1] - other[key][1]).abs().max()) for key in one) < 1e-6
    assert max(float((one[key][0] - other[key][0]).abs().max()) for key in one) > 1e-3


@every_algorithm
def test_a_list_that_does_not_have_one_number_per_network_is_told(name: str) -> None:
    with pytest.raises(ValueError, match=r"_rate has 3 numbers and there are 2 networks"):
        build(name, shaped(2), (1, 2), **rate(name, [1e-4, 2e-3, 1e-3]))


@every_algorithm
def test_a_network_without_seed_is_told(name: str) -> None:
    with pytest.raises(ValueError, match="there are 1 seeds for 2 networks"):
        discover("energypilot.agents")[name].make({})(shaped(2), (1,), CPU)


@every_algorithm
def test_a_setting_outside_its_range_is_told(name: str) -> None:
    with pytest.raises(ValueError, match=r"-2\.0 is not above 0"):
        discover("energypilot.agents")[name].make(rate(name, [1e-3, -2.0]))
