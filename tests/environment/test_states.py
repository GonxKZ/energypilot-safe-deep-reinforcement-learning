"""The states of a trace, read back from what it says."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from energypilot.contracts.simulation import Start
from energypilot.environment.states import states_of
from energypilot.environment.types import StateBatch
from energypilot.simulation.episode import run_episodes
from tests.contracts.compare import assert_same
from tests.contracts.pieces import boxes, community, rule, simulate, started


def test_they_are_the_states_the_simulator_went_through() -> None:
    """Also with a scenario that ends before the other one, and with a month that ends in the middle."""
    bank = community(scenarios=2, homes=2, days=2)
    left = bank.series.period_rows_left.copy()
    left[1, :40] = 40 - np.arange(40)
    bank = replace(bank, last_row=bank.last_row - [11, 0], series=replace(bank.series, period_rows_left=left))
    simulator, control = simulate(bank), rule("self-consumption")

    trace = run_episodes(simulator, control, boxes())
    states = states_of(trace, bank)

    simulator.place(np.arange(2), Start(scenario=np.arange(2)))
    for t in range(48):
        assert_same(StateBatch.of(simulator.state), states[t], "a state is not the one there was", atol=0)
        simulator.advance(control.act(simulator.view()), trace.ruling.power_kw[t])
    assert_same(StateBatch.of(simulator.state), states[48], "nor is the last one", atol=0)
    assert np.array_equal(states.row[-1].numpy(), bank.last_row)
    assert np.array_equal(states.peak_kw[17, 1].numpy(), trace.flows.net_kw[16, 1].clip(0).astype(np.float32))


def test_a_trace_made_by_hand_may_not_say_enough() -> None:
    bank = community(scenarios=1, homes=1, days=1)
    trace = run_episodes(simulate(bank), rule("idle"), boxes())

    with pytest.raises(ValueError, match="held"):
        states_of(replace(trace, flows=replace(trace.flows, device_before_kwh=None)), bank)


def test_a_batch_is_a_copy_with_single_precision() -> None:
    simulator = started(community(scenarios=1, homes=1, days=1))

    states = StateBatch.of(simulator.state)
    simulator.state.battery_kwh[:] = simulator.state.row[:] = 1

    assert states.row.item() == 24
    assert states.battery_kwh.item() == pytest.approx(0.64)
    assert (states.row.dtype, states.battery_kwh.dtype) == (torch.int64, torch.float32)
