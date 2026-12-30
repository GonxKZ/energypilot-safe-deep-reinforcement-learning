"""Problems so small that their answer is known. Each one adds a single thing that may be broken.

They are the probe environments of https://andyljones.com/posts/rl-debugging.html. The networks learn them at once, one each:

0. always the same, and it pays 1: the value has to learn a constant;
1. it pays what is seen, 1 or -1: the value has to look at the observation;
2. two rows, 0 and then 1, and only the second pays: the value has to be discounted;
3. it pays more the closer the action is to half of what is seen: the policy has to move.
"""

from typing import Any

import torch
from torch import Tensor

from energypilot.contracts.learning import Batch, LearnerShape, Rollout
from tests.agents.lessons import Draw

SHAPE = LearnerShape(members=4, features=1, actions=1, budgets=0)
SEEDS = (0, 1, 2, 3)
DISCOUNT = 0.9
SEEN = torch.tensor([-1.0, 0.0, 1.0]).view(1, 3, 1).expand(4, 3, 1)


def _paid(obs: Tensor, action: Tensor) -> Tensor:
    """What each network is paid, [4, B]."""
    seen, done = obs[..., 0], action[..., 0]
    return torch.stack([torch.ones_like(seen[0]), seen[1], (seen[2] > 0.5).float(), -((done[3] - 0.5 * seen[3]) ** 2)])


def _seen(draw: Draw, rows: int) -> Tensor:
    """[4, rows, 1]. In the third problem, the first row of each pair is a 0 and the second a 1."""
    sign = torch.where(draw.uniform(rows, 1) < 0.5, -1.0, 1.0)
    sign[0], sign[2] = 0.0, torch.arange(rows)[:, None] % 2
    return sign


def batch(turn: int, rows: int = 64, around: float | None = None) -> Batch:
    """Transitions of the four problems with any action, or with actions near ``around`` times what is seen."""
    draw = Draw(SEEDS, turn)
    obs = _seen(draw, rows)
    action = draw.uniform(rows, 1, low=-1.0)
    if around is not None:
        action = (around * obs + 0.1 * draw.normal(rows, 1)).clamp(-1, 1)
    ends = torch.ones(4, rows)
    ends[2] = obs[2, :, 0]
    return Batch(
        obs=obs,
        action=action,
        active=torch.ones(4, rows, 1),
        reward=_paid(obs, action),
        cost=torch.zeros(4, rows, 0),
        next_obs=torch.ones(4, rows, 1),
        next_active=torch.ones(4, rows, 1),
        terminal=ends,
        observed=torch.full((4, rows), -torch.inf),
    )


def rollout(learner: Any, turn: int, homes: int = 64) -> Rollout:
    """Two rows of each problem with the actions of the policy. In all but the third, every row is a window."""
    draw = Draw(SEEDS, turn)
    obs = _seen(draw, 2 * homes).view(4, homes, 2, 1).transpose(1, 2)
    active, flat = torch.ones(4, 2, homes, 1), obs.flatten(1, 2)
    with torch.no_grad():
        action = learner.policy.mean(flat) + learner.policy.log_deviation.exp() * draw.normal(2 * homes, 1)
        log_prob = learner.policy.log_prob(flat, action, active.flatten(1, 2)).view(4, 2, homes)
        value = learner.value(flat).view(4, 2, homes, 1)
    following, cut = torch.zeros(4, 2, homes, 1), torch.ones(4, 2, homes)
    following[2, 0], cut[2, 0] = value[2, 1], 0.0
    return Rollout(
        obs=obs,
        action=action.view(4, 2, homes, 1),
        active=active,
        log_prob=log_prob,
        reward=_paid(flat, action).view(4, 2, homes),
        cost=torch.zeros(4, 2, homes, 0),
        value=value,
        next_value=following,
        cut=cut,
    )


def check_values(value: Tensor, tolerance: float) -> None:
    """``value`` is what each network expects from seeing -1, 0 and 1, [4, 3]. The first three have a known answer."""
    expected = [(0, 1, 1.0), (1, 0, -1.0), (1, 2, 1.0), (2, 1, DISCOUNT), (2, 2, 1.0)]
    for network, place, wanted in expected:
        found = value[network, place].item()
        assert abs(found - wanted) < tolerance, f"network {network} expects {found} and not {wanted}"


def check_policy(mean: Tensor, tolerance: float) -> None:
    """What the fourth network does when it sees -1 and 1. ``mean`` is [4, 3, 1]."""
    torch.testing.assert_close(mean[3, [0, 2], 0], torch.tensor([-0.5, 0.5]), rtol=0, atol=tolerance)


def one_state(action: Tensor, reward: Tensor, observed: float = -torch.inf) -> Batch:
    """A home that always sees the same and that ends with each row. ``action`` and ``reward`` are [S, B]."""
    ones = torch.ones_like(action)
    return Batch(
        obs=0 * ones[..., None],
        action=action[..., None],
        active=ones[..., None],
        reward=reward,
        cost=torch.zeros(*action.shape, 0),
        next_obs=0 * ones[..., None],
        next_active=ones[..., None],
        terminal=ones,
        observed=observed * ones,
    )


def every_action(members: int, count: int) -> Tensor:
    """The middle points of ``count`` equal parts of the box, [members, count]."""
    return ((2 * torch.arange(count) + 1) / count - 1).expand(members, -1)
