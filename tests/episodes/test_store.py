"""Records: what is written comes back, and a file that is not whole does not pass for one that is."""

from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import StepRecord
from energypilot.environment.observation import Features, HomeObserver, ObservationSettings
from energypilot.environment.states import states_of
from energypilot.environment.statistics import fact_table, fit_scales
from energypilot.environment.types import StateBatch
from energypilot.episodes.store import Behaviour, ParquetStore, read_header
from energypilot.forecasting.persistence import Persistence
from energypilot.outcomes.budgets import ServiceBudgets
from energypilot.outcomes.reward import MoneyReward
from energypilot.simulation.episode import run_episodes
from tests.contracts.compare import arrays_of
from tests.contracts.pieces import boxes, community, rule, simulate, started


@pytest.fixture(scope="module")
def bank() -> ScenarioBank:
    """Three communities without a limit of their own, by half hours. One of them ends before the others."""
    bank = community(scenarios=3, homes=2, days=1, step_minutes=30, community_import_kw=None)
    return replace(bank, last_row=bank.last_row - [0, 9, 0])


def played(bank: ScenarioBank, name: str = "self-consumption") -> tuple[StepRecord, Behaviour]:
    """What a rule did, signed as if some numbers with a density had decided it."""
    trace, rng = run_episodes(simulate(bank), rule(name), boxes()), np.random.default_rng(0)
    shape = trace.flows.net_kw.shape
    log_mu = np.where(rng.random(shape) < 0.1, np.nan, rng.normal(size=shape))
    behaviour = Behaviour(
        name=f"noisy {name}", codec="floor", sigma=0.25, epsilon=0.1, action=rng.normal(size=(*shape, 3)), log_mu=log_mu
    )
    return trace, behaviour


def test_what_is_written_comes_back(bank: ScenarioBank, tmp_path: Path) -> None:
    trace, behaviour = played(bank)
    store = ParquetStore(tmp_path / "records")

    path = store.write(trace, bank, behaviour)
    trace_read, behaviour_read = store.read(path)

    written, read = arrays_of(trace), arrays_of(trace_read)
    assert list(written) == list(read)
    assert {path.partition(".")[0] for path in written} == {field.name for field in fields(trace)}
    for name, array in written.items():
        assert (array.dtype, array.shape) == (read[name].dtype, read[name].shape), name
        assert np.array_equal(array, read[name], equal_nan=True), name
    assert trace_read.flows.step_hours == 0.5
    assert np.isinf(trace_read.flows.community_import_kw).all()
    assert (behaviour_read.name, behaviour_read.codec) == ("noisy self-consumption", "floor")
    assert (behaviour_read.sigma, behaviour_read.epsilon) == (0.25, 0.1)
    assert np.array_equal(behaviour_read.action, behaviour.action)
    assert np.array_equal(behaviour_read.log_mu, behaviour.log_mu, equal_nan=True)
    assert [file.name for file in path.parent.iterdir()] == [path.name]  # nothing is left halfway


def test_the_file_says_what_it_is(bank: ScenarioBank, tmp_path: Path) -> None:
    trace, behaviour = played(bank)

    path = ParquetStore(tmp_path).write(trace, bank, behaviour)
    header = read_header(path)

    assert path.name == f"noisy-self-consumption-{header.fingerprint[:12]}.parquet"
    assert (header.format, header.codec, header.behaviour) == (1, "floor", "noisy self-consumption")
    assert (header.bank, header.split, header.bank_fingerprint) == ("synthetic", "synthetic", bank.fingerprint)
    assert header.shape == (48, 3, 2)


def test_the_same_episodes_have_the_same_name_and_others_do_not(bank: ScenarioBank, tmp_path: Path) -> None:
    """The time that a decision took is written, but it does not make the episodes others."""
    trace, behaviour = played(bank)
    store = ParquetStore(tmp_path)

    first = store.write(trace, bank, behaviour)
    slower = store.write(replace(trace, decision_ms=trace.decision_ms + 1.0), bank, behaviour)
    other = store.write(trace, bank, replace(behaviour, action=behaviour.action + 1e-12))

    assert first == slower
    assert first != other
    assert store.read(first)[0].decision_ms.min() >= 1.0


def test_anybody_can_open_the_file(bank: ScenarioBank, tmp_path: Path) -> None:
    """One row for each home and hour, with names, with every part of the reward and with every budget."""
    trace, behaviour = played(bank)

    table = pl.read_parquet(ParquetStore(tmp_path).write(trace, bank, behaviour))

    assert table.height == 48 * 3 * 2
    t, n, b = 17, 1, 0
    row = table.row(3 * 2 * t + 2 * n + b, named=True)
    flows, money = trace.flows, MoneyReward().terms(trace, bank)
    assert (row["scenario_id"], row["home_id"], row["flows.row"]) == ("synthetic-1", "home-1-0", 48 + t)
    assert row["flows.net_kw"] == flows.net_kw[t, n, b]
    assert [row[f"flows.unit_kw.{unit}"] for unit in ("battery", "car", "appliance")] == flows.unit_kw[t, n, b].tolist()
    assert [row[f"flows.device_kwh.{unit}"] for unit in ("car", "appliance")] == flows.device_kwh[t, n, b].tolist()
    assert [row[f"action.{i}"] for i in range(3)] == behaviour.action[t, n, b].tolist()
    assert row["reward.energy"] == money.energy[t, n, b]
    assert {name for name in table.columns if name.startswith("reward.")} == {f"reward.{f.name}" for f in fields(money)}
    spent = ServiceBudgets().costs(trace)[t, n, b]
    assert [row[f"cost.{name}"] for name in ServiceBudgets().names] == spent.tolist()


@pytest.mark.parametrize("kept", [0.0, 0.3, 0.9, 0.999])
def test_a_cut_file_is_noticed(bank: ScenarioBank, tmp_path: Path, kept: float) -> None:
    trace, behaviour = played(bank)
    store = ParquetStore(tmp_path)
    path = store.write(trace, bank, behaviour)
    whole = path.read_bytes()
    path.write_bytes(whole[: int(kept * len(whole))])

    with pytest.raises(ValueError, match="damaged"):
        store.read(path)


def test_a_changed_number_is_noticed(bank: ScenarioBank, tmp_path: Path) -> None:
    """A file that is a good Parquet, but where somebody has changed a single value."""
    trace, behaviour = played(bank)
    store = ParquetStore(tmp_path)
    path = store.write(trace, bank, behaviour)
    kept = pl.read_parquet_metadata(path)["energypilot"]
    table = pl.read_parquet(path)
    changed = table.with_columns(pl.col("flows.buy") + pl.when(pl.int_range(pl.len()) == 20).then(1e-9).otherwise(0.0))

    table.write_parquet(path, metadata={"energypilot": kept})
    assert np.array_equal(store.read(path)[0].flows.buy, trace.flows.buy)

    changed.write_parquet(path, metadata={"energypilot": kept})
    with pytest.raises(ValueError, match="not the ones that were written"):
        store.read(path)


def test_only_records_of_this_version_are_read(bank: ScenarioBank, tmp_path: Path) -> None:
    trace, behaviour = played(bank)
    store = ParquetStore(tmp_path)
    path = store.write(trace, bank, behaviour)
    header = pl.read_parquet_metadata(path)["energypilot"]
    another = tmp_path / "another.parquet"

    pl.DataFrame({"kw": [1.0]}).write_parquet(another)
    with pytest.raises(ValueError, match="no record of episodes"):
        store.read(another)
    pl.DataFrame({"kw": [1.0]}).write_parquet(another, metadata={"energypilot": header.replace('"format":1', '"format":2')})
    with pytest.raises(ValueError, match="format 2"):
        store.read(another)


def test_a_policy_sees_the_same_in_a_record_as_when_it_was_there(bank: ScenarioBank, tmp_path: Path) -> None:
    """To learn from what another control did, the observation is rebuilt from the file."""
    trace, behaviour = played(bank)
    store = ParquetStore(tmp_path)
    forecaster, features = Persistence(bank), Features(ObservationSettings(), bank.devices.kind)
    table = fact_table(bank, forecaster, features)
    observer = HomeObserver(features, fit_scales(bank, forecaster, features, table), (0, 1, 2), table=table)

    trace_read, _ = store.read(store.write(trace, bank, behaviour))
    rebuilt = observer.encode(states_of(trace_read, bank))

    simulator, control = started(bank), rule("self-consumption")
    for t in range(48):
        view = simulator.view()
        torch.testing.assert_close(observer.look(view), rebuilt[t], rtol=0, atol=1e-6)
        simulator.advance(control.act(view), trace.ruling.power_kw[t])
    torch.testing.assert_close(observer.encode(StateBatch.of(simulator.state)), rebuilt[-1], rtol=0, atol=1e-6)
