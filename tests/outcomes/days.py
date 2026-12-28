"""A home whose battery and car are told what to do, and a day of it that can be worked out with pencil and paper."""

from dataclasses import replace

import numpy as np

from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.registry import Choice
from energypilot.simulation.batch import BatchSimulator
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import still_bank, with_batteries, with_series, with_session
from tests.contracts.doubles import NoForecast, Scripted


def play(bank: ScenarioBank, script: list[tuple[float, float]], copies: int = 1) -> StepRecord:
    """Every row of ``script`` is the power asked from battery and car, in kW."""
    layer = Choice(name="boxes").make("energypilot.safety")
    everyone = np.arange(copies) % len(bank.ids)
    return run_episodes(BatchSimulator(bank, NoForecast(), copies), Scripted(script), layer, scenarios=everyone)


def a_day() -> ScenarioBank:
    """Four rows of six hours. In the second one, selling costs money, and buying pays."""
    bank = still_bank(rows=4, step_hours=6.0)
    before = [0.0] * 4
    bank = with_series(
        bank,
        load_kw=np.array([*before, 2.0, 0.5, 3.0, 3.0, *before])[:, None],
        pv_kw=np.array([*before, 0.0, 4.0, 0.0, 0.0, *before])[:, None],
        buy=np.array([*before, 0.10, -0.02, 0.50, 0.20, *before]),
        sell=np.array([*before, 0.05, -0.06, 0.05, 0.05, *before]),
        co2_kg=0.2,
    )
    bank = with_batteries(bank, capacity_kwh=np.array([[20.0]]), start_kwh=np.array([[10.0]]), wear_price=np.array([[0.06]]))
    bank = replace(bank, peak_price=np.array([4.0]), peak_floor_kw=np.array([2.5]), peak_share=np.array([0.5]))
    return with_session(bank, first=6, rows=2, arrival=10.0, target=30.0)


# In the third row only 14.49 of the 30 kWh asked from the battery are left above its reserve: 2.415 kW.
SCRIPT = [(1.0, 0.0), (0.5, 0.0), (-5.0, 2.0), (0.0, 1.5)]
METER = [2 + 1, 0.5 - 4 + 0.5, 3 - 2.415 + 2, 3 + 1.5]
