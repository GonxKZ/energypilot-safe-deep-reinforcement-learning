"""Products of density ratios: how much every recorded window counts for a policy that did not record it.

They are kept as logarithms. In a week they go from numbers that a float cannot tell from zero to others that it cannot write.
"""

import torch
from torch import Tensor

from energypilot.contracts.learning import Policy, Trajectories
from energypilot.estimation._weekly import weeks_of


def networks_of(policy: Policy, obs: Tensor, member: int) -> int:
    """How many networks the policy has. The contract does not say it, and an ensemble refuses a tensor of another number."""
    error: RuntimeError | None = None
    for networks in range(member + 1, member + 513):
        try:
            policy.mean(obs[:1].expand(networks, 1, -1))
        except RuntimeError as refused:
            error = error or refused
        else:
            return networks
    raise ValueError(f"the policy has no network {member}, or cannot read {obs.shape[-1]} features") from error


def log_ratios(data: Trajectories, policy: Policy, member: int) -> Tensor:
    """Logarithm of the density of every recorded action under network ``member`` over the one it was drawn with, [n, T].

    Added up along a window, they are the logarithms of its weights.
    """
    n, rows = data.reward.shape
    obs, active = data.obs[:, :rows].flatten(0, 1), data.active[:, :rows].flatten(0, 1)
    everyone = (networks_of(policy, obs, member), n * rows, -1)
    log_pi = policy.log_prob(obs.expand(everyone), data.action.flatten(0, 1).expand(everyone), active.expand(everyone))
    return log_pi[member].view(n, rows).double() - data.log_mu.double()


def effective_sample(log_weight: Tensor) -> Tensor:
    """Windows that would tell as much if all counted the same: the square of the sum over the sum of squares, [T]."""
    total = log_weight.logsumexp(0)
    return torch.where(total.isneginf(), 0, (2 * total - (2 * log_weight).logsumexp(0)).exp())


def corrected(log_weight: Tensor, what: Tensor, q: Tensor, v: Tensor, week: Tensor, *, normalized: bool) -> Tensor:
    """What every window [n] says about the total of ``what`` [n, T] under the policy. Its weekly mean is the estimate.

    ``q`` is a guess of what was still to come after the recorded action and ``v`` its mean over what the policy would do.
    With the guess at zero this is per-decision importance sampling, and with it, the doubly robust estimate.

    The normalized version divides by the mean weight of the row, so its estimate is a quotient. What it gives for a window is
    the change that the window causes in it, which has the same mean and tells the noise of the whole. From the row where no
    window has any weight, it corrects nothing, and what is still to come is what ``v`` said in the one before.
    """
    before = torch.cat([torch.zeros_like(log_weight[:, :1]), log_weight[:, :-1]], 1)
    terms = ((log_weight, what.double() - q.double()), (before, v.double()))
    if not normalized:
        return sum((weight.exp() * term for weight, term in terms), torch.zeros_like(log_weight)).sum(1)
    where, count = weeks_of(week)
    share = 1 / (len(count) * count[where]).double()[:, None]  # every week counts the same
    said = torch.zeros_like(log_weight)
    for weight, term in terms:
        total = (weight + share.log()).logsumexp(0)
        relative = torch.where(total.isneginf(), 0, (weight - total).exp())
        mean = (share * relative * term).sum(0)
        said += mean + relative * (term - mean)
    return said.sum(1)
