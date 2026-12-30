"""On a graphics card, a captured step leaves the same weights as a loose one, bit by bit. Run them with ``-m gpu``."""

from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file  # pyright: ignore[reportUnknownVariableType]

from energypilot.networks.capture import Captured
from tests.agents.lessons import SMALL, batch, build, rollout, shaped

pytestmark = pytest.mark.gpu

SHAPE, SEEDS = shaped(3, budgets=1), (1, 2, 3)
PRICES = torch.tensor([[0.0], [0.5], [4.0]])


class Course:
    """The same lessons for everybody, in tensors that never move. They come from a learner that does not learn."""

    def __init__(self, name: str) -> None:
        self._author = build(name, SHAPE, SEEDS)
        self._from_windows = name == "ppo"
        first = self._lesson(0)
        self.lesson = replace(first, **{field.name: getattr(first, field.name).to("cuda") for field in fields(first)})

    def _lesson(self, turn: int) -> Any:
        return rollout(self._author, SEEDS, turn) if self._from_windows else batch(SHAPE, SEEDS, turn)

    def follow(self, learner: Any, step: Callable[[], Any], turns: range) -> None:
        for turn in turns:
            if turn == 5:
                learner.set_multipliers(PRICES)
            new = self._lesson(turn)
            for field in fields(new):
                getattr(self.lesson, field.name).copy_(getattr(new, field.name))
            step()


def assert_same(one: Any, other: Any) -> None:
    expected, found = one.state(), other.state()
    assert expected.keys() == found.keys()
    for name, value in expected.items():
        assert torch.equal(value, found[name]), name


@pytest.mark.parametrize("name", list(SMALL))
def test_captured_and_loose_learn_the_same_also_after_saving(name: str, tmp_path: Path) -> None:
    course, where = Course(name), torch.device("cuda")
    loose, captured, resumed = (build(name, SHAPE, SEEDS, where) for _ in range(3))
    step = Captured(lambda: captured.update(course.lesson), where)
    course.follow(loose, lambda: loose.update(course.lesson), range(12))

    course.follow(captured, step, range(7))
    save_file(captured.state(), tmp_path / "state.safetensors")
    course.follow(captured, step, range(7, 12))
    assert_same(loose, captured)

    saved = load_file(tmp_path / "state.safetensors")
    captured.load_state(saved)  # the graph that was recorded before goes on being valid
    course.follow(captured, step, range(7, 12))
    assert_same(loose, captured)

    resumed.load_state(saved)  # and whoever starts again records its own
    course.follow(resumed, Captured(lambda: resumed.update(course.lesson), where), range(7, 12))
    assert_same(loose, resumed)


@pytest.mark.parametrize("name", list(SMALL))
def test_a_captured_step_tells_what_it_did(name: str) -> None:
    course, where = Course(name), torch.device("cuda")
    loose, captured = (build(name, SHAPE, SEEDS, where) for _ in range(2))
    step = Captured(lambda: captured.update(course.lesson), where)

    for _ in range(6):
        expected, told = loose.update(course.lesson), step()
        for key, value in expected.items():
            assert torch.equal(value, told[key]), key
