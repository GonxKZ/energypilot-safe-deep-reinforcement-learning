"""How much of what a policy does was tried by the control that made the record."""

from math import inf

import torch
from torch import Generator, Tensor

from energypilot.contracts.learning import Trajectories

NEIGHBOUR = 5
RARE = 0.01  # the percentile of the recorded density that separates inside from outside


def share_outside(data: Trajectories, log_ratio: Tensor) -> float:
    """Share of what the policy does whose density, under the control that recorded, is below the first percentile.

    Nobody can evaluate that density at a new action, because the record only keeps it for its own. But the actions above the
    percentile are all in the record, so what the policy does there is the mean of its ratios ``log_ratio`` [n, T], and
    outside is the rest. If the policy hardly ever repeats a recorded action, the mean falls short and the share is too high:
    it errs on the side of not answering. It is NaN if some action has no density.
    """
    if data.log_mu.isnan().any():
        return float("nan")
    kind = data.active[:, :-1].sum(-1).round()  # densities of one and of two numbers are not in the same units
    inside = torch.zeros((), dtype=torch.float64, device=log_ratio.device)
    for numbers in range(data.active.shape[-1] + 1):
        same = kind == numbers
        if same.any():
            density = data.log_mu[same]
            common = density >= torch.quantile(density, RARE, interpolation="lower")
            inside += (log_ratio[same].double().exp() * common).sum()
    return min(max(1 - float(inside) / kind.numel(), 0.0), 1.0)


def neighbour_distance(data: Trajectories, proposal: Tensor, *, rows: int = 2000) -> float:
    """Distance from what the policy would do, [n, T, A], to its fifth neighbour in the record, over the recorded actions' own.

    A distance of 1 is that of the record itself. It is the median over ``rows`` of them, and the row that a proposal comes
    from does not count as a neighbour, because it always has the same observation.
    """
    obs, active = data.obs[:, :-1].flatten(0, 1), data.active[:, :-1].flatten(0, 1)
    recorded = torch.cat([obs, data.action.flatten(0, 1) * active], 1).float()
    proposed = torch.cat([obs, proposal.flatten(0, 1) * active], 1).float()
    scale = recorded.std(0).clamp(min=0.05)
    recorded, proposed = recorded / scale, proposed / scale
    some = torch.randperm(len(recorded), generator=Generator().manual_seed(0))[:rows].to(recorded.device)

    def median(points: Tensor) -> float:
        found = list[Tensor]()
        for part in torch.split(some, 256):
            distance = torch.cdist(points[part], recorded)
            distance[torch.arange(len(part)), part] = torch.inf
            found.append(distance.topk(NEIGHBOUR, largest=False).values[:, -1])
        return float(torch.cat(found).median())

    there, here = median(proposed), median(recorded)
    if there == here:  # also if both are zero, because the record repeats itself
        return 1.0
    return there / here if here else inf
