"""The options of the ensemble: another start, another activation, normalized layers and a limit for each network."""

from math import sqrt

import pytest
import torch
from torch import Tensor, nn

from energypilot.networks.ensemble import EnsembleLinear, clip_per_network, descend, ensemble_mlp


def generators(*seeds: int) -> list[torch.Generator]:
    return [torch.Generator().manual_seed(seed) for seed in seeds]


@pytest.mark.parametrize(("inputs", "outputs"), [(6, 20), (20, 6), (8, 8)])
def test_with_a_gain_the_weights_of_every_network_are_orthogonal_and_of_that_size(inputs: int, outputs: int) -> None:
    layer = EnsembleLinear(inputs, outputs, generators(1, 2), gain=sqrt(2))

    for weight in layer.weight.detach():
        thin = weight if inputs >= outputs else weight.T
        torch.testing.assert_close(thin.T @ thin, 2 * torch.eye(min(inputs, outputs)), rtol=0, atol=1e-5)
    assert not torch.equal(layer.weight[0], layer.weight[1])
    assert layer.bias.count_nonzero() == 0


def test_each_layer_takes_its_own_gain() -> None:
    net = ensemble_mlp([4, 16, 2], generators(1), gains=(sqrt(2), 0.01))

    first, last = (layer.weight.detach()[0] for layer in net if isinstance(layer, EnsembleLinear))
    torch.testing.assert_close(first.square().sum(1).sqrt(), torch.full((4,), sqrt(2)))  # there are more outputs than inputs
    torch.testing.assert_close(last.square().sum(0).sqrt(), torch.full((2,), 0.01))


def test_the_activation_can_be_another() -> None:
    obs = torch.randn(1, 5, 3, generator=generators(0)[0])
    net = ensemble_mlp([3, 8, 2], generators(1), activation=nn.Tanh)
    first, last = (layer for layer in net if isinstance(layer, EnsembleLinear))

    torch.testing.assert_close(net(obs), last(torch.tanh(first(obs))), rtol=0, atol=0)


def test_with_layer_norm_the_hidden_layers_do_not_grow_with_the_input() -> None:
    obs = torch.randn(2, 50, 3, generator=generators(0)[0])
    plain, calm = (ensemble_mlp([3, 64, 1], generators(1, 2), layer_norm=norm) for norm in (False, True))

    # A home a thousand times farther from the origin. Without the norm, a value grows as much.
    assert (plain(1000 * obs) / plain(obs)).abs().median() > 900
    assert (calm(1000 * obs) - calm(obs)).abs().max() < 0.5


def test_every_network_learns_the_scale_and_the_shift_of_its_own_norm() -> None:
    net = ensemble_mlp([3, 8, 1], generators(1, 2), layer_norm=True)
    obs = torch.randn(2, 5, 3, generator=generators(0)[0])
    shapes = {name: tuple(parameter.shape) for name, parameter in net.named_parameters()}
    assert (shapes["1.scale"], shapes["1.shift"]) == ((2, 1, 8), (2, 1, 8))

    before: Tensor = net(obs)
    with torch.no_grad():
        net.get_parameter("1.shift")[1] += 1.0
    after: Tensor = net(obs)

    assert torch.equal(before[0], after[0])
    assert not torch.isclose(before[1], after[1]).any()


@pytest.mark.parametrize("inputs", [3, 64])
def test_a_layer_with_a_single_output_also_does_the_same_alone_and_in_company(inputs: int) -> None:
    """The libraries have special routines for a matrix with one column, and with a single network they choose another."""
    alone, together = (EnsembleLinear(inputs, 1, generators(*seeds)) for seeds in ((3,), (3, 40, 5, 60)))
    obs = torch.randn(4, 256, inputs, generator=generators(0)[0])
    results: list[list[Tensor]] = []
    for layer, seen in ((alone, obs[:1].clone()), (together, obs.clone())):
        given = seen.requires_grad_()
        values = layer(given)
        slopes = torch.autograd.grad(values.square().sum(), [given, layer.weight, layer.bias])
        results.append([part[0] for part in (values, *slopes)])

    for one, many in zip(*results, strict=True):
        assert torch.equal(one, many)


def test_a_step_leaves_alone_whoever_only_passes_the_gradient_on() -> None:
    """The policy learns through the critic. The critic neither moves nor keeps a gradient for its next step."""
    policy, critic = (ensemble_mlp([3, 8, 3], generators(seed)) for seed in (1, 2))
    before = critic(torch.ones(1, 1, 3)).detach()

    descend(critic(policy(torch.ones(1, 1, 3))).sum(), torch.optim.Adam(policy.parameters(), lr=0.1))

    assert all(parameter.grad is not None for parameter in policy.parameters())
    assert all(parameter.grad is None for parameter in critic.parameters())
    assert torch.equal(critic(torch.ones(1, 1, 3)), before)


def test_each_network_may_have_its_own_limit() -> None:
    weight = nn.Parameter(torch.zeros(3, 1, 1))
    weight.grad = torch.full((3, 1, 1), 4.0)

    clip_per_network([weight], torch.tensor([0.5, 2.0, 100.0]))

    torch.testing.assert_close(weight.grad.flatten(), torch.tensor([0.5, 2.0, 4.0]))
