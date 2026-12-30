"""What a scenario costs, whole and by parts."""

from collections.abc import Callable
from operator import attrgetter

from energypilot.contracts.arrays import Floats
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.metrics._indicator import MONEY, Indicator, Measure, offer, weeks
from energypilot.outcomes.bill import BillTerms, bill_terms


def _part(pick: Callable[[BillTerms], Floats]) -> Measure:
    def measure(trace: StepRecord, bank: ScenarioBank) -> Floats:
        return pick(bill_terms(trace, bank)).mean(-1) / weeks(trace)

    return measure


COMPONENTS = (
    offer(Indicator("cost", MONEY, "lower", _part(BillTerms.total))),
    offer(Indicator("energy_cost", MONEY, "lower", _part(attrgetter("energy")))),
    offer(Indicator("peak_cost", MONEY, "lower", _part(attrgetter("peak")))),
    offer(Indicator("wear_cost", MONEY, "lower", _part(attrgetter("wear")))),
)
