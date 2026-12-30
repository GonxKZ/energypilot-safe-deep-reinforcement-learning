"""A captured step does the same as a loose one. The part that needs a graphics card is run with ``-m gpu``."""

from collections.abc import Callable

import pytest
import torch
from torch import Generator, Tensor, nn

from energypilot.networks.capture import Captured
from energypilot.networks.ensemble import ensemble_mlp
from energypilot.networks.optimizer import EnsembleAdam

CPU = torch.device("cpu")


def test_on_a_processor_it_is_the_same_step_every_time() -> None:
    calls: list[int] = []

    def step() -> int:
        calls.append(1)
        return len(calls)

    captured = Captured(step, CPU)

    assert [captured() for _ in range(5)] == [1, 2, 3, 4, 5]


class Pupil:
    """Two networks that learn to give their input back in spite of some noise."""

    def __init__(self) -> None:
        where = torch.device("cuda")
        self.noise = Generator(where).manual_seed(7)
        self.net = ensemble_mlp([3, 32, 3], [Generator().manual_seed(seed) for seed in (0, 1)]).to(where)
        self.adam = EnsembleAdam(self.net.named_parameters(), torch.tensor([1e-3, 3e-3], device=where), decay=50)
        self.obs = torch.randn(2, 64, 3, generator=Generator().manual_seed(0)).to(where)

    def step(self) -> dict[str, Tensor]:
        drawn = torch.randn(self.obs.shape, device=self.obs.device, generator=self.noise)
        loss = (self.net(self.obs + 0.1 * drawn) - self.obs).square().mean((-1, -2))
        self.adam.descend(loss.sum())
        return {"loss": loss.detach()}

    def weights(self) -> Tensor:
        return nn.utils.parameters_to_vector(self.net.parameters()).detach().cpu()


def run(pupil: Pupil, step: Callable[[], dict[str, Tensor]], times: int) -> list[float]:
    return [step()["loss"].sum().item() for _ in range(times)]


@pytest.mark.gpu
def test_a_captured_step_leaves_the_same_weights_and_tells_the_same_loss() -> None:
    loose, captured = Pupil(), Pupil()

    told = run(captured, Captured(captured.step, captured.obs.device), 20)

    assert told == run(loose, loose.step, 20)
    assert torch.equal(loose.weights(), captured.weights())


@pytest.mark.gpu
def test_the_input_of_a_captured_step_is_changed_in_place() -> None:
    loose, captured = Pupil(), Pupil()
    step = Captured(captured.step, captured.obs.device)
    for turn in range(6):
        for pupil in (loose, captured):
            pupil.obs.copy_(torch.randn(2, 64, 3, generator=Generator().manual_seed(turn)))
        loose.step()
        step()

    assert torch.equal(loose.weights(), captured.weights())
