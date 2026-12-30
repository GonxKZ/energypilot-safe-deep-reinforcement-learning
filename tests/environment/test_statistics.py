"""Where the statistics of an observation come from: only from training homes, and written down."""

from dataclasses import replace
from typing import get_args

import numpy as np
import pytest
from pydantic import ValidationError

from energypilot.contracts.scenario import ScenarioBank, Split
from energypilot.environment.observation import LOST, Features, ObservationSettings, Scales
from energypilot.environment.statistics import UNSEEN_ROOM, fact_table, fit_scales
from energypilot.environment.types import StateBatch
from energypilot.forecasting.persistence import Persistence
from energypilot.simulation.view import view_of
from tests.contracts.banks import with_series
from tests.contracts.pieces import community, started


def fitted(bank: ScenarioBank) -> Scales:
    return fit_scales(bank, Persistence(bank), Features(ObservationSettings(), bank.devices.kind))


def of(scales: Scales, name: str) -> tuple[float, float, float, float]:
    i = scales.names.index(name)
    return scales.mean[i], scales.deviation[i], scales.low[i], scales.high[i]


@pytest.mark.parametrize("split", ["validation", "test"])
def test_only_training_homes_can_give_statistics(split: Split) -> None:
    """Test 4 of the leaks: whoever measures with other homes never gets to have an observation."""
    bank = community(scenarios=1, homes=1, days=1)

    with pytest.raises(ValueError, match=f"only come from training homes.*{split}"):
        fitted(replace(bank, split=split))


def test_the_statistics_say_which_bank_they_come_from_and_nobody_can_change_it_for_another() -> None:
    bank = replace(community(scenarios=1, homes=1, days=1), name="homes-to-learn", split="train", fingerprint="ab" * 32)

    scales = fitted(bank)
    saved = scales.model_dump_json()

    assert (scales.bank, scales.split, scales.fingerprint) == ("homes-to-learn", "train", "ab" * 32)
    assert Scales.model_validate_json(saved) == scales
    for split in set(get_args(Split.__value__)) - {"train", "synthetic"}:
        with pytest.raises(ValidationError, match="split"):
            Scales.model_validate_json(saved.replace('"split":"train"', f'"split":"{split}"'))
    with pytest.raises(ValidationError, match="version"):
        Scales.model_validate_json(saved.replace('"version":1', '"version":2'))


def test_mean_deviation_and_range_are_those_of_the_bank() -> None:
    bank = community(scenarios=3, homes=2, days=4)
    rows = slice(int(bank.first_row[0]) - 1, int(bank.last_row[0]) - 1)  # of what was last measured
    # Every row is played twice: once with the usual rule and once at random.
    load, outdoor = np.tile(bank.series.load_kw[:, rows], 2) / 5, bank.series.outdoor_c[:, rows] / 10

    scales = fitted(bank)

    assert of(scales, "load_last") == pytest.approx((load.mean(), load.std(), *np.quantile(load, (0.001, 0.999))), rel=1e-4)
    assert of(scales, "outdoor_last")[:2] == pytest.approx((outdoor.mean(), outdoor.std()), rel=1e-4)
    assert of(scales, "price_sell")[1] == 0.05  # it hardly moves, but a small change must not look like a huge one
    assert min(scales.deviation) == 0.05
    for mask in LOST:
        assert of(scales, mask) == (0.0, 1.0, 0.0, 0.0)


def test_random_orders_widen_what_the_usual_rule_would_never_do() -> None:
    """The rule never buys to fill the battery at night, and a policy that begins to learn does."""
    bank = community(scenarios=4, homes=2, days=3)

    net = of(fitted(bank), "net_last")

    assert net[3] * 5 > 9.0  # car, battery and home at once, in kW


def test_a_room_without_a_limit_is_worth_the_widest_that_was_seen() -> None:
    bank = community(scenarios=2, homes=2, days=2)
    limit = bank.series.home_import_kw.copy()
    limit[1] = np.inf
    narrow = with_series(bank, home_import_kw=limit)
    endless = community(scenarios=2, homes=2, days=2, home_import_kw=None, community_import_kw=None)

    half, none = of(fitted(narrow), "home_room"), of(fitted(endless), "home_room")

    alone = (bank.series.load_kw - bank.series.pv_kw)[0, 23:71]
    assert half[3] == pytest.approx((5.75 - alone.min()) / 5, rel=0.02)
    assert half[0] == pytest.approx((np.mean((5.75 - alone) / 5) + half[3]) / 2, rel=0.02)
    assert none == (UNSEEN_ROOM, 0.05, 0.0, UNSEEN_ROOM)


def test_the_table_has_the_facts_of_every_row_and_of_the_one_after_the_last() -> None:
    bank = community(scenarios=2, homes=2, days=2)
    bank = replace(bank, last_row=bank.last_row - [0, 7])
    features, forecaster = Features(ObservationSettings(), bank.devices.kind), Persistence(bank)

    table = fact_table(bank, forecaster, features)

    simulator = started(bank)
    assert table.facts.shape[:3] == (2, 49, 2)
    for row in (24, 47, 65):
        simulator.state.row[:] = row
        expected = features.facts(view_of(bank, forecaster, simulator.state))
        assert np.array_equal(table.at(StateBatch.of(simulator.state)).numpy(), expected)


def test_a_table_of_many_rows_is_made_in_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    bank = community(scenarios=2, homes=1, days=2)
    features, forecaster = Features(ObservationSettings(), bank.devices.kind), Persistence(bank)
    whole = fact_table(bank, forecaster, features).facts

    monkeypatch.setattr("energypilot.environment.statistics.AT_ONCE", 10)

    assert np.array_equal(fact_table(bank, forecaster, features).facts.numpy(), whole.numpy())
