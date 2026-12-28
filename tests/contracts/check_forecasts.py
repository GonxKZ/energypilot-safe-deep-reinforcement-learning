"""What a forecast has to fulfil."""

import numpy as np

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import ForecasterFactory, Outlook
from energypilot.contracts.scenario import ScenarioBank
from tests.contracts.compare import arrays_of, assert_same
from tests.contracts.futures import moments, other_future
from tests.contracts.pieces import community


def check_forecast(factory: ForecasterFactory, bank: ScenarioBank | None = None) -> None:
    bank = bank or community()
    forecaster, day = factory(bank), round(24 / bank.step_hours)
    everyone, cut, last = np.arange(len(bank.ids)), moments(bank), bank.last_row - 1
    for horizon in (1, day, 2 * day):
        for row in (cut, last):
            _check_outlook(forecaster.outlook(everyone, row, horizon), bank, row, horizon)
        if forecaster.causal:
            elsewhere = factory(other_future(bank, cut))
            now, then = (one.outlook(everyone, cut, horizon) for one in (forecaster, elsewhere))
            assert_same(now, then, "a causal forecast changes with what has not happened yet", atol=0)


def _check_outlook(told: Outlook, bank: ScenarioBank, row: Ints, horizon: int) -> None:
    everyone, homes, devices = np.arange(row.size), len(bank.homes[0]), len(bank.devices.kind)
    shapes: dict[str, tuple[int, ...]] = dict.fromkeys(("load_kw", "pv_kw"), (row.size, homes, horizon))
    shapes |= dict.fromkeys(("buy", "sell", "co2_kg"), (row.size, horizon))
    shapes |= dict.fromkeys(("plugged", "arrival_kwh", "target_kwh", "departs"), (row.size, homes, devices, horizon))
    for name, array in arrays_of(told).items():
        assert array.shape == shapes[name], f"{name} has the shape {array.shape}, not {shapes[name]}"
        assert array.dtype == (np.bool_ if name in {"plugged", "departs"} else np.float64), f"{name} is {array.dtype}"
        assert name == "arrival_kwh" or np.isfinite(array).all(), f"{name} has values that are not finite"
    assert (told.buy[:, 0] == bank.series.buy[everyone, row]).all(), "the price of the present row is public"
    assert (told.plugged[..., 0] == bank.devices.plugged[everyone, row]).all(), "anybody can see what is plugged in"
    comes = np.zeros_like(told.plugged)
    comes[..., 1:] = told.plugged[..., 1:] & (~told.plugged[..., :-1] | told.departs[..., :-1])
    assert (np.isfinite(told.arrival_kwh) == comes).all(), "an arrival energy belongs to the first row of every new session"
    assert not (told.departs & ~told.plugged).any(), "something leaves without having been there"
