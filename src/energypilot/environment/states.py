"""The states a community went through, read back from a trace."""

from dataclasses import fields, replace

import numpy as np
from torch import device

from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import CommunityState, StepRecord
from energypilot.environment.types import CPU, StateBatch
from energypilot.simulation.batch import state_after


def states_of(trace: StepRecord, bank: ScenarioBank, where: device = CPU) -> StateBatch:
    """The state before every row of a trace [T, N, ...] and after the last one, [T + 1, N], ready to be encoded.

    A copy whose scenario is over keeps the last state it had.
    """
    flows = trace.flows
    if flows.battery_before_kwh is None or flows.battery_full_before_kwh is None or flows.device_before_kwh is None:
        raise ValueError("this trace does not say what the units held when each row began")
    before = CommunityState(
        scenario=flows.scenario,
        row=flows.row,
        battery_kwh=flows.battery_before_kwh,
        battery_full_kwh=flows.battery_full_before_kwh,
        device_kwh=flows.device_before_kwh,
        net_kw=flows.net_before_kw,
        peak_kw=flows.peak_before_kw,
    )
    names = [field.name for field in fields(flows) if isinstance(getattr(flows, field.name), np.ndarray)]
    after = state_after(bank, replace(flows, **{name: getattr(flows, name)[-1] for name in names}))
    joined = {
        field.name: np.concatenate([getattr(before, field.name), getattr(after, field.name)[None]]) for field in fields(before)
    }
    return StateBatch.of(CommunityState(**joined), where)
