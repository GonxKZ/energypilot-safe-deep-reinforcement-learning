"""The loop every control goes through: view, order, meter, safety, physics, record."""

from dataclasses import fields, is_dataclass
from time import perf_counter
from typing import Any

import numpy as np

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Controller, Order, View
from energypilot.contracts.safety import SafetyCase, SafetyLayer
from energypilot.contracts.simulation import Simulator, Start, StepRecord


def stack[T](records: list[T]) -> T:
    """Join records of the same shape along a new first axis."""
    first: Any = records[0]
    if isinstance(first, np.ndarray):
        joined: Any = np.stack([np.asarray(r) for r in records])
        return joined
    if is_dataclass(first):
        make: Any = type(first)
        return make(**{f.name: stack([getattr(r, f.name) for r in records]) for f in fields(first)})
    return records[0]


def play_row(
    simulator: Simulator,
    view: View,
    order: Order,
    safety: SafetyLayer,
    *,
    fallback: Controller | None = None,
    decision_ms: float = 0.0,
) -> StepRecord:
    """Meter, safety and physics of one row. Training and evaluation both come through here."""
    requested = simulator.request(order)
    spare = simulator.request(fallback.act(view)) if fallback is not None and safety.needs_fallback else None
    ruling = safety.rule(SafetyCase(view=view, order=order, requested_kw=requested, fallback_kw=spare, limits=simulator.limits()))
    flows = simulator.advance(order, ruling.power_kw)
    record = StepRecord(
        order=order, requested_kw=requested, ruling=ruling, flows=flows, decision_ms=np.full(view.row.shape[0], decision_ms)
    )
    safety.observe(record)
    return record


def run_episodes(
    simulator: Simulator,
    controller: Controller,
    safety: SafetyLayer,
    *,
    fallback: Controller | None = None,
    scenarios: Ints | None = None,
    seed: int = 0,
) -> StepRecord:
    """Run whole scenarios, one per copy, and return the trace [T, N, ...]. Every scenario of the bank by default."""
    bank = simulator.bank
    chosen = np.arange(len(bank.ids)) if scenarios is None else scenarios
    copies = chosen.shape[0]
    everyone = np.arange(copies)
    simulator.place(everyone, Start(scenario=chosen))
    controller.reset(everyone, seed)
    safety.reset(everyone)
    if fallback is not None:
        fallback.reset(everyone, seed)
    records: list[StepRecord] = []
    for _ in range(int((bank.last_row - bank.first_row)[chosen].max())):
        view = simulator.view()
        begin = perf_counter()
        order = controller.act(view)
        spent = 1e3 * (perf_counter() - begin) / copies
        records.append(play_row(simulator, view, order, safety, fallback=fallback, decision_ms=spent))
    return stack(records)
