"""What a control could have known: what the meters told, the published prices and the declared stays.

Causal forecasts read the past through here, never from the series.
"""

import numpy as np

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Outlook
from energypilot.contracts.scenario import ScenarioBank


def seen(bank: ScenarioBank) -> tuple[Floats, Floats]:
    """Load and sun of every past row, [G, T, B], as a control could have known them."""
    if bank.faults is not None:
        raise ValueError("forecasts do not support faults yet")
    return bank.series.load_kw, bank.series.pv_kw


def same_hour(bank: ScenarioBank, row: Ints, horizon: int, *, before: Ints) -> Ints:
    """Rows [N, H] that stand for the next ``horizon``: themselves, or that hour of the last day known ``before`` a row."""
    day = round(24 / bank.step_hours)
    ahead = row[:, None] + np.arange(horizon)
    days_back = np.maximum(ahead - before[:, None], -1) // day + 1
    return ahead - day * days_back


def public_outlook(bank: ScenarioBank, scenario: Ints, row: Ints, *, load_kw: Floats, pv_kw: Floats) -> Outlook:
    """The given load and sun, [N, B, H], and what is public: announced prices and the declared stay of what is plugged in.

    A price nobody has announced repeats the day before. Nothing is said about the cars to come.
    """
    x, v = bank.series, bank.devices
    horizon: int = load_kw.shape[-1]
    announced = np.minimum(row + x.announced_rows[scenario, row], x.buy.shape[1])
    g, priced = scenario[:, None], same_hour(bank, row, horizon, before=announced)
    ahead, left = np.arange(horizon), v.declared_rows[scenario, row][..., None]
    here = v.plugged[scenario, row][..., None] & (ahead < left)
    return Outlook(
        load_kw=load_kw,
        pv_kw=pv_kw,
        buy=x.buy[g, priced],
        sell=x.sell[g, priced],
        co2_kg=x.co2_kg[g, same_hour(bank, row, horizon, before=row)],
        plugged=here,
        arrival_kwh=np.full(here.shape, np.nan),
        target_kwh=np.where(here, v.target_kwh[scenario, row][..., None], 0.0),
        departs=here & (ahead == left - 1),
    )
