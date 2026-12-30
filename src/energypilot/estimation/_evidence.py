"""All that a record says about a policy, gathered once for every estimator, quantity and policy."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Generator, Tensor

from energypilot.contracts.learning import Policy, Trajectories
from energypilot.estimation._fits import Fit, ramps, recorded_pairs, regress
from energypilot.estimation._networks import learn
from energypilot.estimation._reading import EvidenceSettings, NetworkSettings
from energypilot.estimation._support import neighbour_distance, share_outside
from energypilot.estimation._weights import effective_sample, log_ratios, networks_of


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Evidence:
    """What the record says about one network of a policy."""

    data: Trajectories
    log_ratio: Tensor  # [n, T] of the recorded actions; NaN if the record has no density
    outside: float  # share of what the policy does that the record hardly ever did
    distance: float  # from what the policy does to its fifth neighbour in the record, where 1 is that of the record itself
    q: Tensor  # [K, n, T, 1 + M] what each fit expects from the recorded action to the end, reward first
    v: Tensor  # [K, n, T, 1 + M] the same, if the policy decides from that row on

    @property
    def effective_sample(self) -> float:
        """In the row where fewest windows are left."""
        return float(effective_sample(self.log_ratio.cumsum(1)).min())

    def recorded(self, budget: int | None) -> Tensor:
        """The reward or the use of a budget in every row, [n, T]."""
        budgets = self.data.cost.shape[-1]
        if budget is None:
            return self.data.reward
        if budget not in range(budgets):
            raise ValueError(f"the record counts {budgets} budgets, and none is number {budget}")
        return self.data.cost[..., budget]

    def fitted(self, budget: int | None) -> tuple[Tensor, Tensor, int]:
        """Q and V [K, n, T] of the fits that can be right, and how many cannot.

        No window can give more than its rows left at the largest recorded value. One more row is allowed, because a fit is
        never exact, and at the end of the window that value is all there is.
        """
        what = 0 if budget is None else 1 + budget
        q, v, largest = self.q[..., what], self.v[..., what], self.recorded(budget).abs().max()
        most = largest * torch.arange(q.shape[-1] + 1, 1, -1, device=q.device)
        possible = ((q.abs() <= most) & (v.abs() <= most)).flatten(1).all(1)
        return q[possible], v[possible], int((~possible).sum())


def propose(data: Trajectories, policy: Policy, member: int, settings: EvidenceSettings) -> Tensor:
    """What network ``member`` would do in every recorded state, [draws, n, T + 1, A]. Without noise, one draw says it all."""
    random = Generator(data.obs.device).manual_seed(settings.seed)
    obs, active = data.obs.flatten(0, 1).repeat(settings.draws, 1), data.active.flatten(0, 1).repeat(settings.draws, 1)
    everyone = (networks_of(policy, obs, member), len(obs), -1)
    drawn, _ = policy.sample(obs.expand(everyone), active.expand(everyone), random)
    action = (drawn[member] * active).view(settings.draws, *data.active.shape)
    return action[:1] if bool((action == action[:1]).all()) else action


def gather(data: Trajectories, candidates: Sequence[tuple[Policy, int]], settings: EvidenceSettings) -> list[Evidence]:
    """The evidence about every pair of a policy and the number of one of its networks. Most of the work is shared by all."""
    _check(data)
    with torch.no_grad():
        proposals = [propose(data, policy, member, settings) for policy, member in candidates]
        found = list[Evidence]()
        for (policy, member), proposal, (q, v) in zip(candidates, proposals, fit(data, proposals, settings), strict=True):
            ratio = log_ratios(data, policy, member)
            outside, distance = share_outside(data, ratio), neighbour_distance(data, proposal[0, :, :-1])
            found.append(Evidence(data=data, log_ratio=ratio, outside=outside, distance=distance, q=q, v=v))
    return found


def fit(data: Trajectories, proposals: Sequence[Tensor], settings: EvidenceSettings) -> list[Fit]:
    """What each of the ``settings.fits`` expects of every policy, [K, n, T, 1 + M], given what the policy proposes."""
    how, seeds = settings.fit, range(settings.seed, settings.seed + settings.fits)
    if isinstance(how, NetworkSettings):
        learned = zip(proposals, learn(data, proposals, how, seeds), strict=True)
        fits = [[regress(data, [proposal], basis, ridge=how.ridge)[0] for basis in bases] for proposal, bases in learned]
    else:
        drawn = [ramps(recorded_pairs(data), how.functions, seed) for seed in seeds]
        fits = zip(*(regress(data, proposals, basis, ridge=how.ridge) for basis in drawn), strict=True)
    return [(torch.stack([q for q, _ in one]), torch.stack([v for _, v in one])) for one in fits]


def _check(data: Trajectories) -> None:
    """Axes that do not match would spread in silence, and one number that is not finite ruins every fit."""
    n, rows = data.reward.shape
    numbers, budgets = data.action.shape[-1], data.cost.shape[-1]
    expected = {
        "obs": (n, rows + 1, data.obs.shape[-1]),
        "action": (n, rows, numbers),
        "active": (n, rows + 1, numbers),
        "cost": (n, rows, budgets),
        "log_mu": (n, rows),
        "week": (n,),
    }
    for name, shape in expected.items():
        if getattr(data, name).shape != shape:
            raise ValueError(f"{name} has the axes {tuple(getattr(data, name).shape)} and the reward asks for {shape}")
    for name in ("obs", "action", "active", "reward", "cost"):
        if not getattr(data, name).isfinite().all():
            raise ValueError(f"{name} has numbers that are not finite")
