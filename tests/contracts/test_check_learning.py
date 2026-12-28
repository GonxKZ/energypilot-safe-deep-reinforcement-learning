"""The check of the algorithms catches the ones that count what has no effect, share memory or forget part of their state."""

from collections.abc import Mapping

import pytest
import torch
from torch import Tensor

from energypilot.contracts.learning import Batch, LearnerFactory
from tests.contracts.check_learning import check_learner
from tests.contracts.learners import Cloning, Gaussian, Reinforce


@pytest.mark.parametrize("factory", [Cloning, Reinforce])
def test_the_smallest_algorithm_of_each_kind_is_fine(factory: LearnerFactory) -> None:
    check_learner(factory)


def test_a_density_that_counts_the_charger_of_an_absent_car_is_caught() -> None:
    class Careless(Gaussian):
        def log_prob(self, obs: Tensor, action: Tensor, active: Tensor) -> Tensor:
            return super().log_prob(obs, action, torch.ones_like(active))

    class Odd(Cloning):
        density = Careless

    with pytest.raises(AssertionError, match="a number without effect counts"):
        check_learner(Odd)


def test_multipliers_that_are_kept_without_a_copy_are_caught() -> None:
    class Odd(Cloning):
        def set_multipliers(self, multipliers: Tensor) -> None:
            self._prices = multipliers

    with pytest.raises(AssertionError, match="were they copied"):
        check_learner(Odd)


def test_a_state_without_the_moments_of_the_optimizer_is_caught() -> None:
    class Odd(Cloning):
        def state(self) -> dict[str, Tensor]:
            return {
                name: value for name, value in super().state().items() if not name.endswith(("exp_avg", "exp_avg_sq", "step"))
            }

        def load_state(self, state: Mapping[str, Tensor]) -> None:
            super().load_state(super().state() | dict(state))

    with pytest.raises(AssertionError, match="the state is not enough to go on"):
        check_learner(Odd)


def test_diagnostics_that_mix_the_networks_are_caught() -> None:
    class Odd(Cloning):
        def update(self, batch: Batch) -> Mapping[str, Tensor]:
            return {"loss": super().update(batch)["loss"].mean()}

    with pytest.raises(AssertionError, match="not one value per network"):
        check_learner(Odd)
