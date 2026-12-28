"""The reward of every home, in money and split into terms."""

import numpy as np
from pydantic import NonNegativeFloat

from energypilot.contracts.arrays import Floats
from energypilot.contracts.outcomes import RewardModel, RewardTerms
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Flows, StepRecord
from energypilot.registry import Settings


class RewardSettings(Settings):
    """Prices that are a choice of who trains. Those of the peak and of the wear belong to the bank."""

    service_price: NonNegativeFloat = 5.0  # for each kWh that a device or a home missed
    correction_weight: NonNegativeFloat = 0.1  # for the squared distance between request and execution
    carbon_price: NonNegativeFloat = 0.0  # for each kg of CO2
    ramp_price: NonNegativeFloat = 0.0  # for each kW that the meter moves from the row before, and each hour of the row


def paid(flows: Flows, net_kw: Floats) -> Floats:
    """Money for the energy of the row if the meters read ``net_kw``. It is negative when selling earns something."""
    bought, sold = np.maximum(net_kw, 0.0), np.maximum(-net_kw, 0.0)
    return flows.step_hours * (flows.buy[..., None] * bought - flows.sell[..., None] * sold)


def worn_kwh(flows: Flows) -> Floats:
    """Energy that wore a battery in each home: all that crossed its own, and what a car gave back."""
    battery, devices = flows.unit_kw[..., 0], flows.unit_kw[..., 1:]
    return flows.step_hours * (np.abs(battery) + np.maximum(-devices, 0.0).sum(-1))


class MoneyReward:
    """Every term is compared with a home that moves nothing, so its own demand is neither a prize nor a fault."""

    def __init__(self, settings: RewardSettings | None = None) -> None:
        self._prices = settings or RewardSettings()

    def terms(self, record: StepRecord, bank: ScenarioBank) -> RewardTerms:
        f, g, hours, prices = record.flows, record.flows.scenario, record.flows.step_hours, self._prices
        live = f.live[..., None]
        # During a power cut nobody buys or sells, not even who stands still.
        still_kw = np.where(bank.series.grid_up[g, f.row], f.load_kw - f.pv_kw, 0.0)

        def bought(net_kw: Floats) -> Floats:
            return hours * np.maximum(net_kw, 0.0)

        floor = bank.peak_floor_kw[g][..., None]
        rise_kw = np.maximum(np.maximum(f.net_kw, floor) - np.maximum(f.peak_before_kw, floor), 0.0)
        missed_kwh = f.missing_kwh.sum(-1) + f.unserved_kwh
        rated = np.concatenate([bank.batteries.power_kw[g][..., None], bank.devices.import_kw[g]], -1)
        corrected = np.divide(record.requested_kw - f.unit_kw, rated, out=np.zeros_like(f.unit_kw), where=rated > 0)

        return RewardTerms(
            energy=np.where(live, paid(f, still_kw) - paid(f, f.net_kw), 0.0),
            carbon=np.where(live, prices.carbon_price * f.co2_kg[..., None] * (bought(still_kw) - bought(f.net_kw)), 0.0),
            wear=np.where(live, -bank.batteries.wear_price[g] * worn_kwh(f), 0.0),
            peak=np.where(live, -(bank.peak_price * bank.peak_share)[g][..., None] * rise_kw, 0.0),
            ramp=np.where(live, -prices.ramp_price * hours * np.abs(f.net_kw - f.net_before_kw), 0.0),
            service=np.where(live, -prices.service_price * missed_kwh, 0.0),
            correction=np.where(live, -prices.correction_weight * (corrected**2).sum(-1), 0.0),
        )


_contract: type[RewardModel] = MoneyReward
