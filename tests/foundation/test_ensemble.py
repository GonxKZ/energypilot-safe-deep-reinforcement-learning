"""Many networks in one tensor have to learn as if each one were alone."""

from collections.abc import Callable, Iterator
from functools import partial

import pytest
import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from energypilot.networks.ensemble import clip_per_network, descend, ensemble_mlp, parameters_of


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    """With networks this small, the threads spend more time waiting for each other than working."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def generators(*seeds: int) -> list[torch.Generator]:
    return [torch.Generator().manual_seed(seed) for seed in seeds]


def train(seeds: tuple[int, ...], learn: Callable[[Tensor, Optimizer], None]) -> nn.Sequential:
    """Every network learns its own function from its own examples, which depend only on its seed."""
    net = ensemble_mlp([3, 32, 32, 2], generators(*seeds))
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    obs = torch.stack([torch.randn(64, 3, generator=generator) for generator in generators(*seeds)])
    scale = torch.tensor([[[1.0 + seed]] for seed in seeds])  # some networks have gradients much larger than others
    target = scale * torch.sin(obs.sum(-1, keepdim=True) + torch.tensor([0.0, 1.0]))
    for _ in range(200):
        learn(((net(obs) - target) ** 2).mean((-1, -2)).sum(), optimizer)
    return net


def gap(alone: nn.Sequential, together: nn.Sequential) -> float:
    """Largest difference between the first network of each."""
    pairs = zip(alone.parameters(), together.parameters(), strict=True)
    return max(float((one[0] - many[0]).detach().abs().max()) for one, many in pairs)


@pytest.mark.parametrize("limit", [pytest.param(None, id="without clipping"), pytest.param(0.05, id="clipped at every step")])
def test_the_first_network_learns_the_same_alone_and_in_company(limit: float | None) -> None:
    learn = partial(descend, limit=limit)

    assert gap(train((3,), learn), train((3, 40, 5, 60), learn)) < 1e-6


def test_the_usual_clipping_would_mix_the_networks() -> None:
    def learn(loss: Tensor, optimizer: Optimizer) -> None:
        optimizer.zero_grad()
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
        nn.utils.clip_grad_norm_(parameters_of(optimizer), 0.05)
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]

    assert gap(train((3,), learn), train((3, 40, 5, 60), learn)) > 1e-4


def test_the_clipped_gradient_does_not_depend_on_the_company_even_in_its_last_digit() -> None:
    """Training amplifies a rounding error until two runs have nothing in common, so none may come from here."""
    shapes = [(3, 32), (1, 32), (32, 32), (1, 32), (32, 2), (1, 2)]
    for seed in range(20):
        drawn = [torch.randn(4, *shape, generator=generators(seed)[0]) for shape in shapes]

        def clipped(members: int, drawn: list[Tensor] = drawn) -> list[Tensor]:
            parameters = [nn.Parameter(torch.zeros_like(gradient[:members])) for gradient in drawn]
            for parameter, gradient in zip(parameters, drawn, strict=True):
                parameter.grad = gradient[:members].clone()
            clip_per_network(parameters, 0.05)
            return [parameter.grad[0] for parameter in parameters if parameter.grad is not None]

        for alone, together in zip(clipped(1), clipped(4), strict=True):
            assert torch.equal(alone, together)


def test_every_network_starts_from_its_own_seed() -> None:
    first, second = (ensemble_mlp([4, 8, 2], generators(*seeds)) for seeds in ((1, 2), (2, 1)))

    assert gap(first, second) > 0.1
    for one, other in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(one, other.flip(0), rtol=0, atol=0)


def test_no_network_sees_the_input_of_another() -> None:
    net = ensemble_mlp([3, 16, 2], generators(1, 2))
    obs = torch.randn(2, 5, 3, generator=torch.Generator().manual_seed(0))
    changed = obs.clone()
    changed[1] += 1

    before, after = net(obs), net(changed)

    assert before.shape == (2, 5, 2)
    assert torch.equal(before[0], after[0])
    assert not torch.isclose(before[1], after[1]).any()


def test_the_last_layer_has_no_activation() -> None:
    values: Tensor = ensemble_mlp([3, 16, 1], generators(1))(torch.randn(1, 200, 3, generator=torch.Generator().manual_seed(0)))

    assert (values < 0).any()
    assert (values > 0).any()


def test_the_norm_is_measured_and_clipped_network_by_network() -> None:
    weight, bias = nn.Parameter(torch.zeros(3, 2, 2)), nn.Parameter(torch.zeros(3, 1, 2))
    unused = nn.Parameter(torch.zeros(3, 1))
    weight.grad = torch.tensor([3.0, 0.3, 0.0])[:, None, None].expand(3, 2, 2).clone()
    bias.grad = torch.tensor([4.0, 0.4, 0.0])[:, None, None].expand(3, 1, 2).clone()

    clip_per_network([weight, bias, unused], 1.0)

    # The norms were 8.25, 0.82 and 0. Only the first is above the limit, and it keeps its direction.
    norms = (weight.grad.flatten(1).square().sum(1) + bias.grad.flatten(1).square().sum(1)).sqrt()
    torch.testing.assert_close(norms, torch.tensor([1.0, 0.68**0.5, 0.0]))
    torch.testing.assert_close(weight.grad[0], 0.75 * bias.grad[0].expand(2, 2))
