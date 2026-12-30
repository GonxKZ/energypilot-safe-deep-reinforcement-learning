"""The environment as Gymnasium 1.4 expects it when a window ends and another one begins in the same step."""

from dataclasses import replace
from typing import Any

import gymnasium
import numpy as np
import pytest
import torch
from gymnasium.vector import AutoresetMode
from gymnasium.wrappers.vector import RecordEpisodeStatistics

from energypilot.contracts.scenario import ScenarioBank
from energypilot.environment.vector import HomesVectorEnv
from energypilot.environment.windows import WindowEnv
from tests.contracts.pieces import community
from tests.environment.test_windows import environment


@pytest.fixture(scope="module")
def bank() -> ScenarioBank:
    bank = community(scenarios=2, homes=2, days=2)
    return replace(bank, last_row=bank.last_row - [0, 28])


def pair(bank: ScenarioBank) -> tuple[Any, WindowEnv]:
    """The same communities twice: behind Gymnasium, which does not say what its spaces hold, and as they are."""
    return HomesVectorEnv(environment(bank)), environment(bank)


def test_the_spaces_describe_what_comes_and_goes(bank: ScenarioBank) -> None:
    env, _ = pair(bank)

    obs, info = env.reset(seed=3)

    assert (env.num_envs, env.single_observation_space.shape, env.single_action_space.shape) == (6, (57,), (3,))
    assert env.metadata["autoreset_mode"] is AutoresetMode.SAME_STEP
    assert env.observation_space.contains(obs)
    assert env.observation_space.contains(env.step(env.action_space.sample())[0])
    assert info == {}


def test_the_last_observation_of_a_window_comes_with_the_first_one_of_the_next(bank: ScenarioBank) -> None:
    env, inside = pair(bank)
    env.reset(seed=8)
    inside.begin((8,))
    actions = np.random.default_rng(0).uniform(-1, 1, (60, 6, 3)).astype(np.float32)
    ends = 0

    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        step = inside.step(torch.tensor(action).reshape(3, 2, 3))

        assert obs == pytest.approx(inside.observer.encode(inside.state).reshape(6, -1).numpy())
        assert reward == pytest.approx(step.reward.reshape(-1).numpy())
        assert (truncated.dtype, truncated.tolist()) == (np.bool_, np.repeat(step.cut.numpy() > 0, 2).tolist())
        assert (terminated.dtype, terminated.any()) == (np.bool_, False)
        assert ("final_obs" in info) == truncated.any()
        if truncated.any():
            last = inside.observer.encode(step.after).reshape(6, -1).numpy()
            assert info["_final_obs"].tolist() == truncated.tolist()
            for n in range(6):
                if truncated[n]:
                    assert info["final_obs"][n] == pytest.approx(last[n])
                    assert not np.allclose(info["final_obs"][n], obs[n])
                else:
                    assert info["final_obs"][n] is None
            ends += 1
    assert ends >= 6


def test_the_end_is_told_like_in_the_environments_of_gymnasium(bank: ScenarioBank) -> None:
    same_step = {"autoreset_mode": AutoresetMode.SAME_STEP}
    theirs = gymnasium.make_vec("CartPole-v1", num_envs=2, vectorization_mode="sync", vector_kwargs=same_step)

    def first_end(env: Any) -> dict[str, Any]:
        env.reset(seed=0)
        env.action_space.seed(0)
        for _ in range(500):
            info: dict[str, Any] = env.step(env.action_space.sample())[4]
            if info:
                return info
        raise AssertionError("no episode ends")

    usual, ours = first_end(theirs), first_end(pair(bank)[0])

    assert usual.keys() == ours.keys()
    for name, value in usual.items():
        assert type(value) is type(ours[name]), name
        if isinstance(value, np.ndarray):
            assert (value.dtype, value.ndim) == (ours[name].dtype, ours[name].ndim), name


def test_the_same_seed_begins_the_same_windows(bank: ScenarioBank) -> None:
    env, _ = pair(bank)

    first, second, third = (env.reset(seed=seed)[0] for seed in (1, 1, 2))
    goes_on, _ = env.reset()

    assert np.array_equal(first, second)
    assert not np.array_equal(first, third)
    assert not np.array_equal(third, goes_on)


def test_what_a_user_keeps_does_not_change_afterwards(bank: ScenarioBank) -> None:
    env, _ = pair(bank)
    obs, _ = env.reset(seed=1)
    kept = obs.copy()

    env.step(np.ones((6, 3), np.float32))

    assert np.array_equal(obs, kept)


def test_the_wrappers_of_gymnasium_see_where_every_window_ends(bank: ScenarioBank) -> None:
    env = RecordEpisodeStatistics(HomesVectorEnv(environment(bank)))
    env.reset(seed=4)
    since, lengths = np.zeros(6, np.int64), 0

    for _ in range(60):
        _, _, _, truncated, info = env.step(np.zeros((6, 3), np.float32))
        since += 1
        if truncated.any():
            assert info["episode"]["l"][truncated].tolist() == since[truncated].tolist()
            lengths += 1
        since[truncated] = 0
    assert lengths >= 6
