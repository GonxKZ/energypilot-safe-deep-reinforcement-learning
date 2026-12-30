"""One optimizer teaches many networks, each at its own pace, as if every one had its own."""

from collections.abc import Sequence
from math import cos, pi

import pytest
import torch
from torch import Tensor, nn

from energypilot.networks.ensemble import ensemble_mlp
from energypilot.networks.optimizer import EnsembleAdam


def lesson(seeds: Sequence[int]) -> tuple[Tensor, Tensor]:
    """Examples of each network, which depend only on its seed."""
    obs = torch.stack([torch.randn(64, 3, generator=torch.Generator().manual_seed(100 + seed)) for seed in seeds])
    return obs, torch.sin(obs.sum(-1, keepdim=True) + torch.tensor([0.0, 1.0]))


def train(seeds: Sequence[int], rates: Sequence[float], steps: int = 100, **options: object) -> nn.Module:
    net = ensemble_mlp([3, 16, 2], [torch.Generator().manual_seed(seed) for seed in seeds])
    adam = EnsembleAdam(net.named_parameters(), torch.tensor(rates), **options)  # pyright: ignore[reportArgumentType]
    obs, target = lesson(seeds)
    for _ in range(steps):
        adam.descend((net(obs) - target).square().mean((-1, -2)).sum())
    return net


def gap(one: nn.Module, other: nn.Module, member: int = 0) -> float:
    """Largest difference between the first network of ``one`` and a network of ``other``."""
    pairs = zip(one.parameters(), other.parameters(), strict=True)
    return max(float((a[0] - b[member]).detach().abs().max()) for a, b in pairs)


def test_it_is_the_adam_of_pytorch() -> None:
    net = ensemble_mlp([3, 16, 2], [torch.Generator().manual_seed(seed) for seed in (0, 1)])
    rate = torch.tensor(1e-3).item()  # in single precision, like the rates of the networks
    usual, (obs, target) = torch.optim.Adam(net.parameters(), lr=rate, eps=1e-5), lesson((0, 1))
    for _ in range(100):
        usual.zero_grad()
        (net(obs) - target).square().mean((-1, -2)).sum().backward()  # pyright: ignore[reportUnknownMemberType]
        usual.step()  # pyright: ignore[reportUnknownMemberType]

    ours = train((0, 1), (1e-3, 1e-3), eps=1e-5)

    for one, other in zip(net.parameters(), ours.parameters(), strict=True):
        torch.testing.assert_close(one, other, rtol=0, atol=0)


@pytest.mark.parametrize("member", [0, 1, 2])
def test_each_network_learns_at_its_own_rate_as_if_it_were_alone(member: int) -> None:
    seeds, rates = (3, 40, 5), (1e-4, 3e-3, 1e-3)

    alone, together = train(seeds[member : member + 1], rates[member : member + 1]), train(seeds, rates)

    assert gap(alone, together, member) < 1e-6
    assert gap(train(seeds[member : member + 1], (2e-3,)), together, member) > 1e-3


def test_the_rate_can_fall_to_zero_following_a_cosine() -> None:
    parameter = nn.Parameter(torch.zeros(1, 1, 1))
    adam = EnsembleAdam([("w", parameter)], torch.tensor([0.1]), decay=10)
    moved: list[float] = []
    for _ in range(12):
        before = parameter.item()
        adam.descend(parameter.sum())  # with a constant gradient, Adam moves exactly its rate
        moved.append(before - parameter.item())

    assert moved == pytest.approx([0.1 * 0.5 * (1 + cos(pi * min(step, 10) / 10)) for step in range(12)], abs=1e-6)


def test_each_network_may_have_its_own_limit_for_the_gradient() -> None:
    parameter = nn.Parameter(torch.zeros(2, 1, 1))
    adam = EnsembleAdam([("w", parameter)], torch.tensor([1.0, 1.0]), eps=1.0, limit=torch.tensor([0.5, 10.0]))

    adam.descend(3 * parameter.sum())

    # With an eps of 1, the first step of Adam is g / (g + 1).
    torch.testing.assert_close(parameter.flatten(), torch.tensor([-0.5 / 1.5, -3 / 4]))


def test_its_moments_have_names_and_exist_before_the_first_step() -> None:
    net = ensemble_mlp([3, 4], [torch.Generator().manual_seed(0)])
    adam = EnsembleAdam(net.named_parameters(), torch.tensor([1e-3]))
    before = {name: value.clone() for name, value in adam.moments().items()}
    assert set(before) == {f"{name}.{moment}" for name in ("0.weight", "0.bias") for moment in ("step", "exp_avg", "exp_avg_sq")}

    adam.descend(net(torch.ones(1, 1, 3)).sum())

    after = adam.moments()
    assert after["0.weight.step"].item() == 1
    assert all(not torch.equal(before[name], after[name]) for name in before)
