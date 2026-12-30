"""Which check goes with each folder. A new file with a ``COMPONENT`` is found here without touching anything."""

from collections.abc import Callable
from typing import Any

import pytest

from energypilot.registry import MissingData, catalog
from tests.contracts.check_banks import check_bank
from tests.contracts.check_controls import check_controller, check_oracle
from tests.contracts.check_forecasts import check_forecast
from tests.contracts.check_layers import check_layer
from tests.contracts.check_learning import check_learner
from tests.contracts.check_outcomes import check_metric


def _is_built(component: Any) -> None:
    """The package that brings the folder decides what its components offer, and tests it."""
    assert component is not None


CHECKS: dict[str, Callable[[Any], None]] = {
    "scenarios": check_bank,
    "forecasting": check_forecast,
    "controllers": check_controller,
    "oracles": check_oracle,
    "safety": check_layer,
    "agents": check_learner,
    "metrics": check_metric,
    "estimation": _is_built,
    "sources": _is_built,
    "studies": _is_built,
}


def cases() -> list[tuple[str, str]]:
    """Folder and name of every component there is."""
    return [(folder, name) for folder, offered in catalog().items() for name in sorted(offered)]


def verify(folder: str, name: str) -> None:
    """Build a component with its usual settings and check it. If it cannot be built here, skip it and say why."""
    component = catalog()[folder][name]
    required = [key for key, field in component.settings.model_fields.items() if field.is_required()]
    if required:
        pytest.skip(f"{folder}/{name} needs a value for {', '.join(required)}")
    try:
        built = component.make({})
    except MissingData as error:
        pytest.skip(f"{folder}/{name}: {error}")
    CHECKS[folder](built)
