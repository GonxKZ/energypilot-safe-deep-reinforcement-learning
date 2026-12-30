"""The same environment as Gymnasium expects it, so that an agent written by others can learn in the same conditions."""

from typing import Any

import numpy as np
import torch
from gymnasium.spaces import Box
from gymnasium.vector import AutoresetMode, VectorEnv
from numpy.typing import NDArray
from torch import Tensor

from energypilot.contracts.arrays import Bools, Floats32
from energypilot.environment.windows import WindowEnv


class HomesVectorEnv(VectorEnv[Floats32, Floats32, NDArray[Any]]):
    """Every home is an environment. The four of a community share their windows, so they always end them together.

    The window that ends and the one that begins share a step: the observation is already that of the new one, and the last of
    the old one goes in ``info["final_obs"]``. ``terminated`` is always false, because the end of a window ends nothing.
    """

    def __init__(self, env: WindowEnv) -> None:
        self._env = env
        self.metadata = {"render_modes": [], "autoreset_mode": AutoresetMode.SAME_STEP}
        copies, homes = env.state.battery_kwh.shape
        self.num_envs = copies * homes
        features, numbers = len(env.observer.names), len(env.codec.names)
        self.single_observation_space = Box(-np.inf, np.inf, (features,), np.float32)
        self.observation_space = Box(-np.inf, np.inf, (self.num_envs, features), np.float32)
        self.single_action_space = Box(-1.0, 1.0, (numbers,), np.float32)
        self.action_space = Box(-1.0, 1.0, (self.num_envs, numbers), np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Floats32, dict[str, Any]]:
        super().reset(seed=seed)
        self._env.begin(None if seed is None else range(seed, seed + self._env.networks))
        return self._seen(), {}

    def step(self, actions: Floats32) -> tuple[Floats32, Floats32, Bools, Bools, dict[str, Any]]:
        copies, homes = self._env.state.battery_kwh.shape
        done = self._env.step(torch.as_tensor(actions).reshape(copies, homes, -1))
        cut = np.repeat(done.cut.cpu().numpy() > 0, homes)
        info: dict[str, Any] = {}
        if cut.any():  # the arrays with an underscore in front say whose is each thing
            last, final_obs = self._flat(self._env.observer.encode(done.after)), np.full(self.num_envs, None, object)
            for n in np.flatnonzero(cut):
                final_obs[n] = last[n]
            info = {"final_obs": final_obs, "_final_obs": cut.copy(), "final_info": {}, "_final_info": cut.copy()}
        return self._seen(), done.reward.cpu().numpy().reshape(-1), np.zeros(self.num_envs, np.bool_), cut, info

    def _seen(self) -> Floats32:
        return self._flat(self._env.observer.encode(self._env.state))

    def _flat(self, obs: Tensor) -> Floats32:
        return obs.cpu().numpy().reshape(self.num_envs, -1)
