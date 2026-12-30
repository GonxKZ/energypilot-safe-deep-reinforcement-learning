"""Whether the five algorithms learn to use a battery for one day. 0 is an idle battery and 1 the best plan.

    uv run python -m tests.agents.learning ppo sac cloning iql cql --seeds 5 --where cuda

Each algorithm leaves a file in results/algorithms, and those that already have it are not repeated. The tests run a short
version of the first two.
"""

import argparse
import shlex
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from pydantic import JsonValue
from torch import Generator, Tensor

from energypilot import provenance
from energypilot.contracts.learning import Batch, LearnerShape, Rollout
from energypilot.networks.capture import Captured
from energypilot.registry import discover
from energypilot.runs import write_json
from tests.agents.battery import CPU, FEATURES, HOURS, Days, rule, score

RESULTS = Path("results/algorithms")
COMMON: dict[str, JsonValue] = {"hidden": [64, 64], "discount": 1.0, "reward_scale": 10.0}
CRITICS: dict[str, JsonValue] = COMMON | {"actor_rate": 1e-3, "critic_rate": 1e-3, "target_rate": 0.01}
SETTINGS: dict[str, dict[str, JsonValue]] = {
    "ppo": COMMON | {"learning_rate": 1e-3, "minibatches": 8, "deviation": 0.6},
    "sac": CRITICS,
    "cloning": {"hidden": [64, 64], "learning_rate": 1e-3},
    "iql": CRITICS | {"expectile": 0.8, "beta": 3.0, "decay_steps": 6000},
    "cql": CRITICS | {"conservatism": 1.0},
}
# How long each one learns in the long version and how often it is judged. A turn is 32 days for PPO, 8 days for SAC and a
# gradient step for those that learn from a record.
TURNS = {"ppo": (120, 20), "sac": (100, 20), "cloning": (3000, 1000), "iql": (6000, 2000), "cql": (6000, 2000)}

type Progress = Iterator[int]  # the transitions that each network has seen after each turn


@dataclass(frozen=True, slots=True)
class Mark:
    turn: int
    transitions: int
    scores: list[float]  # one per seed


def learn(name: str, seeds: Sequence[int], turns: int, every: int, where: torch.device = CPU) -> list[Mark]:
    """What an algorithm scores every so many turns. All the networks learn at once."""
    shape = LearnerShape(members=len(seeds), features=FEATURES, actions=1, budgets=0)
    learner = discover("energypilot.agents")[name].make(SETTINGS[name])(shape, seeds, where)
    noise = Generator(where).manual_seed(sum(seeds))
    progress = {"ppo": _by_windows, "sac": _by_days}.get(name, _from_a_record)(learner, noise)
    marks: list[Mark] = []
    for turn, transitions in zip(range(1, turns + 1), progress, strict=False):
        if turn % every == 0:
            with torch.no_grad():
                marks.append(Mark(turn, transitions, score(lambda obs: learner.policy.mean(obs)[..., 0], len(seeds), where)))
    return marks


def _by_windows(learner: Any, noise: Generator, homes: int = 32) -> Progress:
    """It goes through whole days with its present policy and learns from them."""
    members, where = learner.shape.members, noise.device

    def window() -> Rollout:
        days, rows = Days.drawn(members, homes, noise), dict[str, list[Tensor]]()
        active = torch.ones(members, homes, 1, device=where)
        for _ in range(HOURS):
            obs = days.obs()
            with torch.no_grad():
                action, log_prob = learner.policy.sample(obs, active, noise)
                row = {"obs": obs, "action": action, "active": active, "log_prob": log_prob, "value": learner.value(obs)}
            row |= {"reward": days.step(action[..., 0]), "cost": active[..., :0]}
            for name, part in row.items():
                rows.setdefault(name, []).append(part)
        whole = {name: torch.stack(parts, 1) for name, parts in rows.items()}
        following, cut = whole["value"].roll(-1, 1), torch.zeros(members, HOURS, homes, device=where)
        following[:, -1], cut[:, -1] = 0.0, 1.0  # the day ends, and nothing follows it
        return Rollout(**whole, next_value=following, cut=cut)

    lesson = window()
    step = Captured(lambda: learner.update(lesson), where)
    seen = 0
    while True:
        step()
        seen += HOURS * homes
        yield seen
        _overwrite(lesson, window())


def _by_days(learner: Any, noise: Generator, homes: int = 8, at_random: int = 1500) -> Progress:
    """The first hours it does anything, to fill its memory. From then on, it learns four times after each hour."""
    members, where = learner.shape.members, noise.device
    memory, active = Memory(members, 50_000, where), torch.ones(members, homes, 1, device=where)

    def study() -> None:
        for _ in range(4):
            learner.update(memory.lot(128, noise))

    step, seen = Captured(study, where), 0
    while True:
        days = Days.drawn(members, homes, noise)
        for _ in range(HOURS):
            obs = days.obs()
            if seen < at_random:
                action = 2 * torch.rand(members, homes, 1, device=where, generator=noise) - 1
            else:
                with torch.no_grad():
                    action, _ = learner.policy.sample(obs, active, noise)
            reward = days.step(action[..., 0])
            memory.add(obs, action, reward, days.obs(), last=days.hour == HOURS)
            seen += homes
            if seen >= at_random:
                step()
        yield seen


def _from_a_record(learner: Any, noise: Generator) -> Progress:
    """It never touches a battery: it learns from days of the rule with a lot of chance."""
    members, where = learner.shape.members, noise.device
    memory = Memory(members, 400 * HOURS, where)
    days = Days.drawn(members, 400, noise)
    for _ in range(HOURS):
        obs = days.obs()
        action = by_chance(obs, noise)
        memory.add(obs, action[..., None], days.step(action), days.obs(), last=days.hour == HOURS)
    step = Captured(lambda: learner.update(memory.lot(256, noise)), where)
    while True:
        step()
        yield 400 * HOURS


def by_chance(obs: Tensor, noise: Generator) -> Tensor:
    """What the record shows: a third of the times the rule, with some noise, and otherwise any action."""
    drawn = torch.rand(2, *obs.shape[:-1], device=obs.device, generator=noise)
    around = rule(obs) + 0.1 * torch.randn(obs.shape[:-1], device=obs.device, generator=noise)
    return torch.where(drawn[0] < 0.35, around.clamp(-1, 1), 2 * drawn[1] - 1)


class Memory:
    """The last transitions of each network, in tensors that never move, so that a captured step can read them."""

    def __init__(self, members: int, size: int, where: torch.device) -> None:
        def room(*shape: int, of: float = 0.0) -> Tensor:
            return torch.full((members, size, *shape), of, device=where)

        self._rows = Batch(
            obs=room(FEATURES),
            action=room(1),
            active=room(1, of=1.0),
            reward=room(),
            cost=room(0),
            next_obs=room(FEATURES),
            next_active=room(1, of=1.0),
            terminal=room(),
            observed=room(of=-torch.inf),
        )
        self._size, self._added = size, 0
        self._filled = torch.zeros((), dtype=torch.int64, device=where)
        self._members = torch.arange(members, device=where)[:, None]

    def add(self, obs: Tensor, action: Tensor, reward: Tensor, next_obs: Tensor, *, last: bool) -> None:
        place = (self._added + torch.arange(obs.shape[1], device=obs.device)) % self._size
        rows = self._rows
        rows.obs[:, place], rows.action[:, place], rows.reward[:, place], rows.next_obs[:, place] = obs, action, reward, next_obs
        rows.terminal[:, place] = float(last)
        self._added += len(place)
        self._filled.fill_(min(self._added, self._size))

    def lot(self, rows: int, noise: Generator) -> Batch:
        """Some of them at random, each network its own."""
        drawn = torch.rand(len(self._members), rows, device=noise.device, generator=noise) * self._filled
        place = drawn.long().minimum(self._filled - 1)
        return Batch(**{field.name: getattr(self._rows, field.name)[self._members, place] for field in fields(Batch)})


def _overwrite(old: Rollout, new: Rollout) -> None:
    for field in fields(Rollout):
        getattr(old, field.name).copy_(getattr(new, field.name))


def main(arguments: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+", choices=list(SETTINGS))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--where", type=torch.device, default=CPU)
    parser.add_argument("--folder", type=Path, default=RESULTS)
    parser.add_argument("--turns", type=int, help="fewer turns than usual, to try it")
    asked = parser.parse_args(arguments)
    asked.folder.mkdir(parents=True, exist_ok=True)
    for name in asked.names:
        file = asked.folder / f"battery-{name}.json"
        if file.exists():
            sys.stdout.write(f"{file} already exists\n")
            continue
        turns, every = (asked.turns, asked.turns) if asked.turns else TURNS[name]
        result = _recorded(name, list(range(asked.seeds)), turns, every, asked.where, shlex.join(arguments))
        write_json(file, result)
        sys.stdout.write(f"{name}: {result['marks']}\n")


def _recorded(name: str, seeds: list[int], turns: int, every: int, where: torch.device, arguments: str) -> dict[str, Any]:
    """The marks with everything needed to know where they come from."""
    began, started, pace = perf_counter(), datetime.now().astimezone().isoformat(timespec="seconds"), provenance.Pace()
    with pace:
        marks = learn(name, seeds, turns, every, where)
    return {
        "command": f"python -m tests.agents.learning {arguments}",
        "started": started,
        **provenance.source(),
        "algorithm": name,
        "settings": SETTINGS[name],
        "seeds": seeds,
        "where": str(where),
        "references": {"rule": score(rule)[0], "record": score(lambda obs: by_chance(obs, Generator().manual_seed(0)))[0]},
        "marks": [asdict(mark) for mark in marks],
        "duration_s": round(perf_counter() - began, 1),
        "frequency_ghz": pace.mean_ghz and round(pace.mean_ghz, 3),
        "versions": provenance.versions(),
        **provenance.machine(),
    }


if __name__ == "__main__":
    main(sys.argv[1:])
