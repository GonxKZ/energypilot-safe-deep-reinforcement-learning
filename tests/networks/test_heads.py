"""Every density against its exact value, which SciPy gives, also where a policy hardly moves from an end of the box."""

from collections.abc import Callable
from math import log, pi

import numpy as np
import pytest
import torch
from scipy import integrate, stats
from torch import Tensor, nn

from energypilot.networks.heads import LEAST_DEVIATION, FreeNormal, SquashedNormal, TruncatedNormal

type Head = SquashedNormal | TruncatedNormal | FreeNormal

DRAWS = 20_000


def noise(*shape: int, seed: int = 0) -> Tensor:
    return torch.randn(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))


def squashed() -> SquashedNormal:
    """Its network repeats the observation, so the observation says the centre and the log-deviation."""
    return SquashedNormal(nn.Identity())


def truncated(centre: float, deviation: float, actions: int = 1) -> tuple[TruncatedNormal, Tensor]:
    """A head with that centre and that deviation, and the observation that asks for them."""
    head = TruncatedNormal(nn.Identity(), actions, torch.tensor([deviation], dtype=torch.float64))
    return head, torch.full((1, 1, actions), centre, dtype=torch.float64).atanh()


@pytest.mark.parametrize(
    ("centre", "log_deviation"),
    [
        pytest.param(0.3, -1.0, id="in the middle"),
        pytest.param(4.0, 0.0, id="near an end"),
        pytest.param(-12.0, 1.5, id="saturated"),
        pytest.param(25.0, -5.0, id="so saturated that its tangent is 1"),
    ],
)
def test_the_density_of_a_squashed_sample_is_exact(centre: float, log_deviation: float) -> None:
    drawn = noise(1, 1000, 1)
    obs = torch.tensor([centre, log_deviation], dtype=torch.float64).expand(1, 1000, 2)

    action, density = squashed().act(obs, torch.ones(1, 1000, 1), drawn)

    before = (centre + np.exp(log_deviation) * drawn).numpy()
    # Another way to write 1 - tanh^2, so that both do not share a mistake: it is 1 / cosh^2.
    exact = stats.norm.logpdf(before, centre, np.exp(log_deviation)) + 2 * (np.logaddexp(before, -before) - log(2))
    np.testing.assert_allclose(density.numpy(), exact[..., 0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(action.numpy(), np.tanh(before), rtol=0, atol=1e-12)


def test_the_usual_approximation_would_be_far_from_a_saturated_policy() -> None:
    """Why the density is not written as log(1 - a^2 + 1e-6), as many libraries do."""
    before = torch.tensor([12.0], dtype=torch.float64)

    approximation = torch.log(1 - torch.tanh(before).square() + 1e-6)

    exact = -2 * (np.logaddexp(12.0, -12.0) - log(2))
    assert abs(float(approximation) - exact) > 8


@pytest.mark.parametrize("centre", [0.0, 0.7, -0.999, 1 - 1e-9])
@pytest.mark.parametrize("deviation", [LEAST_DEVIATION + 1e-6, 0.3, 5.0])
def test_the_density_of_a_truncated_normal_is_exact(centre: float, deviation: float) -> None:
    head, obs = truncated(centre, deviation)
    action = torch.linspace(-1, 1, 201, dtype=torch.float64).view(1, -1, 1)

    density = head.log_prob(obs.expand(1, 201, 1), action, torch.ones(1, 201, 1))

    ends = ((-1 - centre) / deviation, (1 - centre) / deviation)
    exact = stats.truncnorm.logpdf(action.numpy(), *ends, loc=centre, scale=deviation)
    np.testing.assert_allclose(density.detach().numpy(), exact[..., 0], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(("centre", "deviation"), [(0.2, 0.3), (0.999, 0.06), (-0.5, 5.0)])
def test_the_draws_of_a_truncated_normal_follow_it(centre: float, deviation: float) -> None:
    head, obs = truncated(centre, deviation)
    many = obs.expand(1, DRAWS, 1)

    action, density = head.sample(many, torch.ones(1, DRAWS, 1), torch.Generator().manual_seed(0))

    assert action.abs().max() <= 1
    exact = stats.truncnorm((-1 - centre) / deviation, (1 - centre) / deviation, loc=centre, scale=deviation)
    assert stats.kstest(action.detach().numpy().ravel(), exact.cdf).pvalue > 0.01
    torch.testing.assert_close(density, head.log_prob(many, action, torch.ones(1, DRAWS, 1)))


def test_the_deviation_of_a_truncated_normal_never_goes_below_its_minimum() -> None:
    head, _ = truncated(0.0, 0.3)
    torch.testing.assert_close(head.deviation, torch.full((1, 1, 1), 0.3, dtype=torch.float64))

    with torch.no_grad():
        head.spare.fill_(-50.0)

    assert head.deviation.item() == pytest.approx(LEAST_DEVIATION)


def test_a_truncated_normal_that_would_start_below_its_minimum_is_told() -> None:
    with pytest.raises(ValueError, match=r"cannot start with a deviation of 0\.05"):
        TruncatedNormal(nn.Identity(), 1, torch.tensor([0.3, LEAST_DEVIATION]))


def test_every_network_starts_with_its_own_deviation() -> None:
    wanted = torch.tensor([0.1, 0.5])
    cut, free = TruncatedNormal(nn.Identity(), 3, wanted), FreeNormal(nn.Identity(), 3, wanted)

    torch.testing.assert_close(cut.deviation, wanted.view(2, 1, 1).expand(2, 1, 3))
    torch.testing.assert_close(free.log_deviation.exp(), wanted.view(2, 1, 1).expand(2, 1, 3))


def test_the_density_of_a_free_normal_is_exact_outside_the_box_too() -> None:
    head = FreeNormal(nn.Identity(), 1, torch.tensor([0.6], dtype=torch.float64))
    action = torch.linspace(-4, 4, 101, dtype=torch.float64).view(1, -1, 1)
    centre = torch.full_like(action, 0.9)

    density = head.log_prob(centre, action, torch.ones(1, 101, 1))

    exact = stats.norm.logpdf(action.numpy(), 0.9, 0.6)
    np.testing.assert_allclose(density.detach().numpy(), exact[..., 0], rtol=0, atol=1e-6)


def test_the_entropy_of_a_free_normal_is_the_exact_one() -> None:
    head = FreeNormal(nn.Identity(), 3, torch.tensor([0.6, 0.6]))
    active = torch.tensor([[[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]]).expand(2, 2, 3)

    entropy = head.entropy(active)

    torch.testing.assert_close(entropy, torch.tensor([2 * float(stats.norm.entropy(scale=0.6)), 0.0]).expand(2, 2))


# One observation of each head, so that the same properties can be asked to the three.
HEADS: list[tuple[str, Callable[[], Head], list[float]]] = [
    ("squashed", squashed, [0.4, -1.2, -1.0, 0.5]),
    ("truncated", lambda: TruncatedNormal(nn.Identity(), 2, torch.tensor([0.4])), [0.4, -1.2]),
    ("free", lambda: FreeNormal(nn.Identity(), 2, torch.tensor([0.4])), [0.4, -1.2]),
]
every_head = pytest.mark.parametrize(("make", "obs"), [head[1:] for head in HEADS], ids=[head[0] for head in HEADS])


@every_head
def test_a_sample_and_its_density_agree_with_log_prob(make: Callable[[], Head], obs: list[float]) -> None:
    head, active, many = make().double(), torch.ones(1, 1000, 2), torch.tensor(obs, dtype=torch.float64).expand(1, 1000, -1)

    action, density = head.sample(many, active, torch.Generator().manual_seed(0))

    torch.testing.assert_close(head.log_prob(many, action, active), density, rtol=0, atol=1e-6)


@every_head
def test_the_density_adds_up_to_one(make: Callable[[], Head], obs: list[float]) -> None:
    head, given = make().double(), torch.tensor(obs, dtype=torch.float64).view(1, 1, -1)
    end = 8.0 if isinstance(head, FreeNormal) else 1.0

    def density(action: float) -> float:
        """Of the first action. The second has no effect, so it does not count."""
        both = torch.tensor([[[action, 0.0]]], dtype=torch.float64)
        return head.log_prob(given, both, torch.tensor([[[1.0, 0.0]]])).exp().item()

    assert integrate.quad(density, -end, end, epsabs=1e-9)[0] == pytest.approx(1.0, abs=1e-6)


@every_head
def test_an_action_without_effect_changes_neither_the_density_nor_the_gradient(
    make: Callable[[], Head], obs: list[float]
) -> None:
    active = torch.tensor([[[1.0, 0.0]]])

    def learned(second: float) -> tuple[Tensor, list[Tensor]]:
        head, given = make(), torch.tensor([[obs]], requires_grad=True)
        density = head.log_prob(given, torch.tensor([[[0.3, second]]]), active)
        return density, list(torch.autograd.grad(density.sum(), [given, *head.parameters()]))

    (one, slopes), (other, others) = learned(-0.9), learned(0.8)

    assert torch.equal(one, other)
    for slope, same in zip(slopes, others, strict=True):
        assert torch.equal(slope, same)
        assert slope.isfinite().all()
        assert slope[..., 1].item() == 0.0  # neither the centre nor the deviation of the second action moves


@every_head
def test_the_mean_is_the_action_without_noise(make: Callable[[], Head], obs: list[float]) -> None:
    head, given = make(), torch.tensor([[obs]])

    wanted = torch.tensor([[[0.4, -1.2]]])
    torch.testing.assert_close(head.mean(given), wanted if isinstance(head, FreeNormal) else torch.tanh(wanted))


@pytest.mark.parametrize("action", [1.0, -1.0])
def test_an_action_at_an_end_of_the_box_has_a_finite_density(action: float) -> None:
    """In single precision, the tangent of 10 is already 1."""
    density = squashed().log_prob(torch.tensor([[[0.0, 0.0]]]), torch.tensor([[[action]]]), torch.ones(1, 1, 1))

    assert density.isfinite().all()


def test_the_gradient_of_a_squashed_sample_goes_through_the_noise() -> None:
    obs = torch.tensor([[[0.4, -1.0]]], dtype=torch.float64, requires_grad=True)

    def both(given: Tensor) -> tuple[Tensor, Tensor]:
        return squashed().act(given, torch.ones(1, 1, 1), torch.tensor([[[0.7]]], dtype=torch.float64))

    assert torch.autograd.gradcheck(both, (obs,))


def test_a_truncated_normal_can_be_fitted_to_actions_that_are_at_the_ends() -> None:
    """Many actions of an expert are there. The maximum likelihood has to be finite and lead the centre to the end."""
    head = TruncatedNormal(nn.Identity(), 1, torch.tensor([0.5]))
    obs = torch.zeros(1, 1, 1, requires_grad=True)
    optimizer = torch.optim.Adam([obs, *head.parameters()], lr=0.2)
    for _ in range(60):
        optimizer.zero_grad()
        (-head.log_prob(obs, torch.ones(1, 1, 1), torch.ones(1, 1, 1))).sum().backward()  # pyright: ignore[reportUnknownMemberType]
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]

    assert head.mean(obs).item() > 0.99
    assert head.deviation.item() < 0.1


def test_the_constant_of_the_normal_is_the_one_of_the_books() -> None:
    head, zero = FreeNormal(nn.Identity(), 1, torch.ones(1)), torch.zeros(1, 1, 1)

    density = head.log_prob(zero, zero, torch.ones(1, 1, 1))

    assert density.item() == pytest.approx(-0.5 * log(2 * pi))
