"""The critics that SAC, IQL and CQL share."""

import pytest
import torch
from torch import Generator, Tensor

from energypilot.agents._critics import Critics, bellman_error
from tests.agents.lessons import batch, shaped

SHAPE = shaped(2)


def critics(count: int = 2, costs: int = 2, *, layer_norm: bool = False) -> Critics:
    generators = [Generator().manual_seed(seed) for seed in (1, 2)]
    return Critics(SHAPE, costs, count, [16, 16], generators, layer_norm=layer_norm)


def ask(judges: Critics, turn: int = 0) -> tuple[Tensor, Tensor]:
    """Everything that they say of some homes, and the worst of it."""
    lesson = batch(SHAPE, (1, 2), turn)
    return judges(lesson.obs, lesson.action, lesson.active), judges.worst(lesson.obs, lesson.action, lesson.active)


def test_the_worst_is_the_lowest_reward_and_the_highest_costs() -> None:
    values, worst = ask(critics(count=3))

    assert values.shape == (2, 3, 32, 3)
    assert not torch.isclose(values[:, 0], values[:, 1]).any()  # they start from other weights
    assert torch.equal(worst[..., 0], values[..., 0].min(1).values)
    assert torch.equal(worst[..., 1:], values[..., 1:].max(1).values)


def test_a_single_critic_is_believed() -> None:
    values, worst = ask(critics(count=1))

    assert torch.equal(worst, values[:, 0])


def test_without_costs_they_only_talk_about_the_reward_and_say_the_same() -> None:
    (alone, _), (values, _) = ask(critics(costs=0)), ask(critics(costs=2))

    assert alone.shape == (2, 2, 32, 1)
    assert torch.equal(alone, values[..., :1])


def test_a_number_without_effect_changes_no_value() -> None:
    judges, lesson = critics(), batch(SHAPE, (1, 2), 0)
    changed = torch.where(lesson.active > 0, lesson.action, 5.0)

    assert not torch.equal(changed, lesson.action)
    assert torch.equal(judges(lesson.obs, lesson.action, lesson.active), judges(lesson.obs, changed, lesson.active))


@pytest.mark.parametrize("rate", [0.0, 0.005, 1.0])
def test_the_targets_take_a_part_of_the_way(rate: float) -> None:
    """With 1 they are the critics themselves, which is the same as not having them."""
    judges, others = critics(), critics()
    targets = judges.target()
    with torch.no_grad():
        for parameter in judges.parameters():
            parameter.add_(1.0)

    targets.follow(judges, torch.tensor([rate, 1.0]))

    for slow, fast, start in zip(targets.parameters(), judges.parameters(), others.parameters(), strict=True):
        torch.testing.assert_close(slow[:2], start[:2] + rate, rtol=0, atol=1e-6)  # the two critics of the first network
        assert torch.equal(slow[2:], fast[2:])
        assert not slow.requires_grad


def test_with_layer_norm_no_action_is_worth_much_more_than_those_already_seen() -> None:
    """Outside what was seen, a ReLU grows with the distance. The norm keeps it (Ball et al., 2023)."""

    def far(judges: Critics) -> float:
        obs, active = torch.zeros(2, 1, SHAPE.features), torch.ones(2, 1, SHAPE.actions)
        near, away = (judges(obs, torch.full_like(active, distance), active) for distance in (1.0, 1000.0))
        return (away - near).abs().max().item()

    assert far(critics(layer_norm=False)) > 20
    assert far(critics(layer_norm=True)) < 2


def test_the_error_is_averaged_over_the_homes_and_added_over_the_rest() -> None:
    values = torch.zeros(2, 3, 5, 2)
    target = torch.tensor([1.0, 2.0]).expand(2, 5, 2)

    torch.testing.assert_close(bellman_error(values, target), torch.tensor([3 * (1.0 + 4.0)] * 2))
