"""Stable-Baselines3 with the same weights, to compare one step of ours with one of theirs."""

from collections.abc import Iterable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import Tensor, nn

FEATURES, ACTIONS = 5, 2


class Nowhere(gym.Env[Any, Any]):
    """Stable-Baselines3 asks an environment for the shapes. Nothing happens in this one."""

    observation_space = spaces.Box(-np.inf, np.inf, (FEATURES,), np.float32)
    action_space = spaces.Box(-1.0, 1.0, (ACTIONS,), np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        return np.zeros(FEATURES, np.float32), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        return np.zeros(FEATURES, np.float32), 0.0, False, False, {}


def theirs(algorithm: Any, homes: int, **options: Any) -> Any:
    """One of their algorithms, silent and on the processor."""
    model = algorithm("MlpPolicy", DummyVecEnv([Nowhere] * homes), device="cpu", seed=0, **options)
    model.set_logger(configure(None, []))
    return model


def layers(*modules: Iterable[nn.Module]) -> list[nn.Linear]:
    return [layer for module in modules for layer in module if isinstance(layer, nn.Linear)]


def as_ours(linear: Sequence[Sequence[nn.Linear]], prefix: str) -> dict[str, Tensor]:
    """Weights of some of their networks with our names. They keep [outputs, inputs] and we [networks, inputs, outputs]."""
    named: dict[str, Tensor] = {}
    for place, same in enumerate(zip(*linear, strict=True)):
        named[f"{prefix}{2 * place}.weight"] = torch.stack([layer.weight.detach().T for layer in same])
        named[f"{prefix}{2 * place}.bias"] = torch.stack([layer.bias.detach()[None] for layer in same])
    return named
