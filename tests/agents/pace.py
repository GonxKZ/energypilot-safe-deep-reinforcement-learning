"""Milliseconds of a gradient step on a graphics card, sent operation by operation or captured in a graph.

    uv run python -m tests.agents.pace --networks 10 30

It leaves results/algorithms/pace.json. The size of the problem is the one of the main scenario and the settings are those with
which every algorithm starts.
"""

import argparse
import shlex
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from pydantic import JsonValue
from torch import Tensor

from energypilot import provenance
from energypilot.contracts.learning import Batch, LearnerShape, Rollout
from energypilot.networks.capture import LOOSE, Captured
from energypilot.registry import discover
from energypilot.runs import write_json
from tests.agents.learning import RESULTS

FEATURES, ACTIONS, HOMES = 60, 4, 256
ROWS, WINDOWS = 24, 64  # of PPO, which takes 80 gradient steps from them
CASES: list[tuple[str, dict[str, JsonValue], int]] = [  # algorithm, settings and budgets
    ("sac", {}, 0),
    ("sac", {}, 2),
    ("cloning", {}, 0),
    ("iql", {}, 0),
    ("cql", {"sampled_actions": 4}, 0),
    ("cql", {"sampled_actions": 10}, 0),
    ("ppo", {"minibatches": 8}, 0),
    ("ppo", {"minibatches": 8}, 2),
]


def lesson(name: str, shape: LearnerShape, where: torch.device) -> Any:
    """Numbers without meaning of the right size."""

    def drawn(*size: int) -> Tensor:
        return torch.randn(shape.members, *size, device=where)

    if name != "ppo":
        actions = drawn(HOMES, shape.actions).tanh()
        return Batch(
            obs=drawn(HOMES, shape.features),
            action=actions,
            active=torch.ones_like(actions),
            reward=drawn(HOMES),
            cost=drawn(HOMES, shape.budgets).abs(),
            next_obs=drawn(HOMES, shape.features),
            next_active=torch.ones_like(actions),
            terminal=torch.zeros_like(actions[..., 0]),
            observed=drawn(HOMES),
        )
    action = drawn(ROWS, WINDOWS, shape.actions)
    return Rollout(
        obs=drawn(ROWS, WINDOWS, shape.features),
        action=action,
        active=torch.ones_like(action),
        log_prob=-action.square().sum(-1) / 2,
        reward=drawn(ROWS, WINDOWS),
        cost=drawn(ROWS, WINDOWS, shape.budgets).abs(),
        value=drawn(ROWS, WINDOWS, 1 + shape.budgets),
        next_value=drawn(ROWS, WINDOWS, 1 + shape.budgets),
        cut=torch.zeros_like(action[..., 0]),
    )


def milliseconds(step: Callable[[], object], seconds: float) -> float:
    """Of each call, on average, once the card has finished all of them."""
    torch.cuda.synchronize()
    began, calls = perf_counter(), 0
    while perf_counter() - began < seconds:
        for _ in range(5):
            step()
        torch.cuda.synchronize()
        calls += 5
    return 1000 * (perf_counter() - began) / calls


def measured(name: str, settings: dict[str, JsonValue], budgets: int, networks: int, seconds: float) -> dict[str, JsonValue]:
    where = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    shape = LearnerShape(members=networks, features=FEATURES, actions=ACTIONS, budgets=budgets)
    learner = discover("energypilot.agents")[name].make(settings)(shape, range(networks), where)
    given = lesson(name, shape, where)
    step = Captured(lambda: learner.update(given), where)
    for _ in range(LOOSE):
        step()
    loose = milliseconds(lambda: learner.update(given), seconds)
    began = perf_counter()
    step()
    torch.cuda.synchronize()
    captured_in = perf_counter() - began
    captured = milliseconds(step, seconds)
    gradients = 80 if name == "ppo" else 1
    return {
        "algorithm": name,
        "settings": settings,
        "budgets": budgets,
        "networks": networks,
        "loose_ms": round(loose / gradients, 3),
        "captured_ms": round(captured / gradients, 3),
        "capture_s": round(captured_in, 2),
        "memory_mb": torch.cuda.max_memory_allocated() // 2**20,
        "frequency_ghz": provenance.frequency_ghz(),
        "processor_w": processor_watts(),
    }


def processor_watts() -> float | None:
    """What the package of an AMD processor takes now. Without it, a time measured on a laptop with a cap says little."""
    for sensor in Path("/sys/class/hwmon").glob("*/power1_average"):
        if sensor.with_name("name").read_text().strip() == "amdgpu":
            return int(sensor.read_text()) / 1e6
    return None


def main(arguments: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--networks", type=int, nargs="+", default=[10, 30])
    parser.add_argument("--seconds", type=float, default=2.0, help="of each measurement")
    parser.add_argument("--file", type=Path, default=RESULTS / "pace.json")
    asked = parser.parse_args(arguments)
    torch.backends.cuda.matmul.allow_tf32 = True  # as whoever trains will do it
    began, started = perf_counter(), datetime.now().astimezone().isoformat(timespec="seconds")
    times: list[JsonValue] = []
    for networks, (name, settings, budgets) in product(asked.networks, CASES):
        times.append(measured(name, settings, budgets, networks, asked.seconds))
        sys.stdout.write(f"{times[-1]}\n")
        sys.stdout.flush()
    asked.file.parent.mkdir(parents=True, exist_ok=True)
    found: dict[str, JsonValue] = {
        "command": f"python -m tests.agents.pace {shlex.join(arguments)}".strip(),
        "started": started,
        **provenance.source(),
        "homes": HOMES,
        "features": FEATURES,
        "actions": ACTIONS,
        "times": times,
        "card": torch.cuda.get_device_name(),
        "duration_s": round(perf_counter() - began, 1),
        "versions": dict(provenance.versions()),
        **provenance.machine(),
    }
    write_json(asked.file, found)


if __name__ == "__main__":
    main(sys.argv[1:])
