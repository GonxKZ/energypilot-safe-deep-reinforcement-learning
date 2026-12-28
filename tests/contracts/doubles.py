"""Stand-ins for the pieces a test does not look at."""

from energypilot.contracts.arrays import Ints
from energypilot.contracts.control import Outlook


class NoForecast:
    """For simulators of physics alone. Whoever asks it about the future finds out that nobody should."""

    causal = True

    def outlook(self, scenario: Ints, row: Ints, horizon: int) -> Outlook:
        raise AssertionError("nothing in this test should need a forecast")
