"""The scale of the observations is measured once and travels with the weights."""

import pytest
import torch
from torch import nn

from energypilot.networks.normalizer import FrozenNormalizer


def examples() -> torch.Tensor:
    drawn = torch.randn(4, 500, 3, generator=torch.Generator().manual_seed(0))
    return drawn * torch.tensor([1.0, 20.0, 0.001]) + torch.tensor([0.0, -7.0, 6.4])


def test_what_it_measured_comes_out_with_mean_zero_and_deviation_one() -> None:
    scaled = FrozenNormalizer.measured(examples())(examples()).flatten(0, 1)

    torch.testing.assert_close(scaled.mean(0), torch.zeros(3), rtol=0, atol=1e-3)
    torch.testing.assert_close(scaled.std(0)[:2], torch.ones(2), rtol=0, atol=1e-3)


def test_what_hardly_moved_in_training_is_not_blown_up() -> None:
    """The capacity of a battery moves 0.001 kWh in a week and 0.2 in a year, which would be hundreds of deviations."""
    normalizer = FrozenNormalizer.measured(examples(), least=0.05)

    a_year_later = normalizer(torch.tensor([0.0, -7.0, 6.4 - 0.2]))

    assert abs(a_year_later[2].item()) == pytest.approx(4.0, abs=0.01)


def test_nothing_that_comes_later_changes_it() -> None:
    normalizer = FrozenNormalizer.measured(examples()).train()
    before = {name: value.clone() for name, value in normalizer.state_dict().items()}

    normalizer(1000 * examples())

    assert list(before) == ["mean", "deviation"]
    assert list(normalizer.parameters()) == []  # no optimizer can touch them
    for name, value in normalizer.state_dict().items():
        assert torch.equal(value, before[name])


def test_it_travels_with_the_weights() -> None:
    net, copy = (nn.Sequential(FrozenNormalizer(torch.zeros(3), torch.ones(3)), nn.Linear(3, 1)) for _ in range(2))
    net[0] = FrozenNormalizer.measured(examples())

    copy.load_state_dict(net.state_dict())

    torch.testing.assert_close(copy(examples()), net(examples()), rtol=0, atol=0)


def test_an_example_that_is_not_a_number_is_told() -> None:
    broken = examples()
    broken[1, 7, 2] = torch.nan

    with pytest.raises(ValueError, match="feature 2 has examples that are not finite"):
        FrozenNormalizer.measured(broken)
