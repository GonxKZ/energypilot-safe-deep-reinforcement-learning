"""The sum of what a learner was paid. To compare controls, the cost is better: it has no prices chosen for learning."""

from energypilot.contracts.arrays import Floats
from energypilot.contracts.outcomes import Metric
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import MONEY, Indicator, weekly
from energypilot.outcomes.reward import MoneyReward, RewardSettings
from energypilot.registry import Component


def _build(prices: RewardSettings) -> Metric:
    def measure(trace: StepRecord, bank: ScenarioBank) -> Floats:
        return weekly(trace, MoneyReward(prices).terms(trace, bank).total())

    return Indicator("return", MONEY, "higher", measure)


COMPONENTS = (Component("return", RewardSettings, _build),)
