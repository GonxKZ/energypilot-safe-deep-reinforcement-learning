"""What an observation needs to know of a whole bank: the facts of every row, and what the features are usually worth."""

from collections.abc import Sequence

import numpy as np
import torch
from torch import device

from energypilot.contracts.arrays import Floats, Floats32, Ints
from energypilot.contracts.control import Controller, Forecaster, Order, View
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import CommunityState
from energypilot.environment.actions import Floor
from energypilot.environment.observation import LOST, ROOMS, SMALLEST_DEVIATION, FactTable, Features, Scales
from energypilot.environment.reference import play_reference
from energypilot.environment.states import states_of
from energypilot.environment.types import CPU
from energypilot.safety.boxes import Boxes
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes
from energypilot.simulation.view import view_of

AT_ONCE = 4096  # communities; more would only need more memory
UNSEEN_ROOM = 2.0  # 10 kW for each home: what a room is worth if no home of the bank had a limit


def fact_table(bank: ScenarioBank, forecaster: Forecaster, features: Features, where: device = CPU) -> FactTable:
    """The facts of every row that is decided and of the one after the last, as the view of each one shows them."""
    if bank.faults is not None and bank.faults.meter_frozen.any():
        raise ValueError(
            f"the bank {bank.name!r} has meters that repeat an old reading. What they show depends on what the control did "
            "before, and a stored state does not say it: this observation can only come from a view"
        )
    scenarios, homes, devices = bank.devices.capacity_kwh.shape
    longest = int((bank.last_row - bank.first_row).max()) + 1
    g, since = (axis.ravel() for axis in np.indices((scenarios, longest)))
    row = np.minimum(bank.first_row[g] + since, bank.last_row[g])
    parts: list[Floats32] = []
    for some in np.array_split(np.arange(g.size), max(g.size // AT_ONCE, 1)):
        nothing = np.zeros((some.size, homes))
        state = CommunityState(
            scenario=g[some],
            row=row[some],
            battery_kwh=nothing,
            battery_full_kwh=nothing,
            device_kwh=np.zeros((some.size, homes, devices)),
            net_kw=nothing,
            peak_kw=nothing,
        )
        parts.append(features.facts(view_of(bank, forecaster, state)))
    facts = np.concatenate(parts).reshape(scenarios, longest, homes, -1)
    return FactTable(torch.as_tensor(facts, device=where), torch.tensor(bank.first_row, device=where))


def fit_scales(bank: ScenarioBank, forecaster: Forecaster, features: Features, table: FactTable | None = None) -> Scales:
    """The statistics of every feature over a training bank.

    Half of the states are those of the usual rule. The other half come from orders at random, because a policy goes
    through places like those before it has learned anything.
    """
    if bank.split not in ("train", "synthetic"):
        raise ValueError(
            f"the statistics of an observation can only come from training homes, and {bank.name!r} is a bank for {bank.split}"
        )
    table = table or fact_table(bank, forecaster, features)
    simulator = BatchSimulator(bank, forecaster, len(bank.ids))
    seen: list[torch.Tensor] = []
    for trace in (play_reference(bank, forecaster), run_episodes(simulator, _AnyOrder(bank.devices.kind), Boxes())):
        states = states_of(trace, bank, table.facts.device)[:-1][torch.tensor(trace.flows.live)]
        seen.append(features.join(table.at(states), states).flatten(0, -2).cpu())
    # One feature at a time, because in double precision all of them together would need a gigabyte.
    columns = (torch.cat([part[:, i] for part in seen]).double().numpy() for i in range(len(features.names)))
    summaries = [_summary(name, column) for name, column in zip(features.names, columns, strict=True)]
    mean, deviation, low, high = zip(*summaries, strict=True)
    return Scales(
        bank=bank.name,
        split=bank.split,
        fingerprint=bank.fingerprint,
        names=features.names,
        mean=mean,
        deviation=deviation,
        low=low,
        high=high,
    )


def _summary(name: str, column: Floats) -> tuple[float, float, float, float]:
    """Mean, deviation and percentiles 0.1 and 99.9 of what was measured. A room without a limit counts as the most seen."""
    finite = column[np.isfinite(column)]
    low, high = np.quantile(finite, (0.001, 0.999)) if finite.size else (0.0, UNSEEN_ROOM if name in ROOMS else 0.0)
    known = np.minimum(column[~np.isnan(column)], high) if name in ROOMS else finite
    if name in LOST or not known.size:
        return 0.0, 1.0, float(low), float(high)  # so that a lost measurement is exactly 1
    return float(known.mean()), max(float(known.std()), SMALLEST_DEVIATION), float(low), float(high)


class _AnyOrder:
    """A policy that has not learned anything yet."""

    name = "any order"
    causal = True

    def __init__(self, kinds: Sequence[str]) -> None:
        self._form = Floor(kinds)

    def reset(self, copies: Ints, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, view: View) -> Order:
        shape = (*view.last_load_kw.shape, len(self._form.names))
        return self._form.decode(self._rng.uniform(-1.0, 1.0, shape), view)


_control: type[Controller] = _AnyOrder
