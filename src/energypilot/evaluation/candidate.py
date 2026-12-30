"""What is compared."""

from dataclasses import dataclass

from energypilot.registry import Choice

FORECASTING, CONTROLLERS = "energypilot.forecasting", "energypilot.controllers"
ORACLES, SAFETY = "energypilot.oracles", "energypilot.safety"


@dataclass(frozen=True, slots=True, kw_only=True)
class Candidate:
    """A control, or an oracle whose plan is followed, with its own forecast and safety layer."""

    method: str  # name in the tables
    control: Choice
    oracle: bool = False  # look ``control`` up among the oracles
    forecaster: Choice
    safety: Choice
    fallback: Choice | None = None
    seeds: tuple[int, ...] = (0,)  # one per network of a learned control; each of them plays every scenario
