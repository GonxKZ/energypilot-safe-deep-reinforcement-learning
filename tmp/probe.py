"""How wrong the networks of the test are, before and after learning."""
import time
import torch
from torch import Generator
from energypilot.contracts.learning import Trajectories
from energypilot.estimation._evidence import fit
from energypilot.estimation._reading import EvidenceSettings, NetworkSettings

random, numbers = Generator().manual_seed(0), (1, 4)
obs = (2 * torch.rand(600, 1, 6, generator=random) - 1).expand(-1, 3, -1)
action = 2 * torch.rand(600, 2, 1, generator=random) - 1
data = Trajectories(obs=obs, action=action, active=torch.ones(600, 3, 1), reward=action[..., 0].abs(), cost=torch.zeros(600, 2, 0), log_mu=torch.zeros(600, 2), week=torch.arange(600) % 5)
true = [action[:, 0, 0].abs() + obs[:, 0, number].abs() for number in numbers]
for width in (8, 16, 32):
    for rate in (1e-3, 3e-3, 1e-2):
        for steps in (20, 500, 1000, 2000):
            began = time.perf_counter()
            how = NetworkSettings(steps=steps, width=width, batch=64, rate=rate, follows=0.1)
            fits = fit(data, [obs[None, ..., [number]] for number in numbers], EvidenceSettings(fits=2, fit=how))
            wrong = [[round(float(x), 3) for x in (q[:, :, 0, 0] - total).square().mean(1).sqrt()] for (q, _), total in zip(fits, true, strict=True)]
            print(width, rate, steps, wrong, round(time.perf_counter() - began, 1), flush=True)
