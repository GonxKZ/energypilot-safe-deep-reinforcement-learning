"""What happened and who decided it, in a Parquet file with one row for each home and hour.

The observation is not there. ``environment.states.states_of`` rebuilds the state of every row, and an observer does the rest.
"""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pyarrow as pa  # pyright: ignore[reportMissingTypeStubs]
from numpy.typing import NDArray
from pyarrow import parquet  # pyright: ignore[reportMissingTypeStubs]

from energypilot.contracts.arrays import Floats
from energypilot.contracts.control import Order
from energypilot.contracts.outcomes import ConstraintModel, RewardModel
from energypilot.contracts.safety import Ruling
from energypilot.contracts.scenario import ScenarioBank, Split
from energypilot.contracts.simulation import Flows, StepRecord
from energypilot.environment.states import states_of
from energypilot.environment.types import StateBatch
from energypilot.outcomes.budgets import ServiceBudgets
from energypilot.outcomes.reward import MoneyReward
from energypilot.registry import Settings
from energypilot.runs import write_whole

arrow: Any = pa  # neither of them ships type information
pq: Any = parquet
FORMAT = 1  # one more whenever a record gains or loses a field, because the files of before do not have it
KEY = b"energypilot"  # of the header, among the metadata of the file


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Behaviour:
    """Who acted and with which density, so that the record can be learned from and evaluated later."""

    name: str
    codec: str  # form of the action the numbers belong to
    sigma: float
    epsilon: float
    action: Floats  # [T, N, B, A] proposed
    log_mu: Floats  # [T, N, B] NaN if the control has no density


class EpisodeStore(Protocol):
    def write(self, trace: StepRecord, bank: ScenarioBank, behaviour: Behaviour) -> Path: ...

    def read(self, path: Path) -> tuple[StepRecord, Behaviour]: ...


class States(Protocol):
    """The state before every row of a trace and after the last one, [T + 1, N], ready for ``Observer.encode``."""

    def __call__(self, trace: StepRecord, bank: ScenarioBank) -> StateBatch: ...


class Header(Settings):
    """What a file says about itself. ``bank_fingerprint`` tells which scenarios it was recorded in."""

    format: Literal[1] = FORMAT
    bank: str
    split: Split
    bank_fingerprint: str
    step_hours: float
    behaviour: str
    codec: str
    sigma: float
    epsilon: float
    shape: tuple[int, int, int]  # rows, communities and homes
    of_a_community: tuple[str, ...]  # arrays with one number for each community, which its homes repeat
    of_a_home: dict[str, tuple[str, ...]]  # the rest, with the names along their last axis if they have one more
    fingerprint: str  # SHA-256 of every array but the time that the decisions took


class ParquetStore:
    """One file for each trace, called like who decided and like what it holds. The same episodes always give the same name."""

    def __init__(self, folder: Path, reward: RewardModel | None = None, budgets: ConstraintModel | None = None) -> None:
        """``reward`` and ``budgets`` only fill the columns for whoever opens the file: reading it does not need them."""
        self._folder = folder
        self._reward = reward or MoneyReward()
        self._budgets = budgets or ServiceBudgets()

    def write(self, trace: StepRecord, bank: ScenarioBank, behaviour: Behaviour) -> Path:
        arrays = _arrays(trace) | {"action": behaviour.action, "log_mu": behaviour.log_mu}
        units = ("battery", *bank.devices.kind)
        labels = {
            path: tuple(str(i) for i in range(array.shape[3])) if path == "action" else units[-array.shape[3] :]
            for path, array in arrays.items()
            if array.ndim == 4
        }
        header = Header(
            bank=bank.name,
            split=bank.split,
            bank_fingerprint=bank.fingerprint,
            step_hours=trace.flows.step_hours,
            behaviour=behaviour.name,
            codec=behaviour.codec,
            sigma=behaviour.sigma,
            epsilon=behaviour.epsilon,
            shape=(arrays["log_mu"].shape[0], arrays["log_mu"].shape[1], arrays["log_mu"].shape[2]),
            of_a_community=tuple(path for path, array in arrays.items() if array.ndim == 2),
            of_a_home={path: labels.get(path, ()) for path, array in arrays.items() if array.ndim > 2},
            fingerprint=_fingerprint(arrays),
        )
        columns = _to_read(trace, bank)
        for path, array in (arrays | self._accounts(trace, bank)).items():
            if array.ndim == 4:
                names = labels.get(path) or self._budgets.names
                columns |= {f"{path}.{name}": array[..., i] for i, name in enumerate(names)}
            else:
                columns[path] = np.broadcast_to(array[..., None], header.shape) if array.ndim == 2 else array
        table = arrow.table({path: np.ascontiguousarray(column).reshape(-1) for path, column in columns.items()})
        table = table.replace_schema_metadata({KEY: header.model_dump_json()})
        self._folder.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9.-]+", "-", behaviour.name)
        path = self._folder / f"{name}-{header.fingerprint[:12]}.parquet"
        write_whole(path, lambda draft: pq.write_table(table, draft, compression="zstd"))
        return path

    def read(self, path: Path) -> tuple[StepRecord, Behaviour]:
        header = read_header(path)
        try:
            arrays = _stacked(pq.read_table(path), header)
        except (arrow.ArrowException, OSError, KeyError) as error:
            raise ValueError(f"{path} is damaged: {error}") from error
        if _fingerprint(arrays) != header.fingerprint:
            raise ValueError(f"{path} is damaged: its numbers are not the ones that were written")
        trace = StepRecord(
            order=Order(**_inside(arrays, "order")),
            requested_kw=arrays["requested_kw"],
            ruling=Ruling(**_inside(arrays, "ruling")),
            flows=Flows(step_hours=header.step_hours, **_inside(arrays, "flows")),
            decision_ms=arrays["decision_ms"],
        )
        return trace, Behaviour(
            name=header.behaviour,
            codec=header.codec,
            sigma=header.sigma,
            epsilon=header.epsilon,
            action=arrays["action"],
            log_mu=arrays["log_mu"],
        )

    def _accounts(self, trace: StepRecord, bank: ScenarioBank) -> dict[str, NDArray[Any]]:
        """Every part of the reward and every budget: to look at them, because whoever learns counts them again."""
        terms = self._reward.terms(trace, bank)
        rewards = {f"reward.{field.name}": getattr(terms, field.name) for field in fields(terms)}
        return rewards | {"cost": self._budgets.costs(trace)}


def read_header(path: Path) -> Header:
    """What the file says about itself, without reading its columns."""
    try:
        metadata: Mapping[bytes, bytes] = pq.read_metadata(path).metadata or {}
    except arrow.ArrowException as error:  # the index of a Parquet file is at its end, so a cut one has none
        raise ValueError(f"{path} is damaged or is not a Parquet file: {error}") from error
    if KEY not in metadata:
        raise ValueError(f"{path} is a Parquet file, but no record of episodes")
    version = dict(json.loads(metadata[KEY])).get("format")
    if version != FORMAT:
        raise ValueError(f"{path} has the format {version}, and this version only reads the {FORMAT}")
    return Header.model_validate_json(metadata[KEY])


def _arrays(record: Any, name: str = "") -> dict[str, NDArray[Any]]:
    """Every array of a record, by the path of its field."""
    if is_dataclass(record):
        parts = [_arrays(getattr(record, field.name), f"{name}.{field.name}".lstrip(".")) for field in fields(record)]
        return {path: array for part in parts for path, array in part.items()}
    return {name: record} if isinstance(record, np.ndarray) else {}


def _stacked(table: Any, header: Header) -> dict[str, NDArray[Any]]:
    """The columns of a file as the arrays that they came from."""

    def column(name: str) -> NDArray[Any]:
        values: NDArray[Any] = table.column(name).to_numpy()
        return values.reshape(header.shape)

    arrays = {name: column(name)[..., 0] for name in header.of_a_community}
    for name, labels in header.of_a_home.items():
        arrays[name] = np.stack([column(f"{name}.{label}") for label in labels], -1) if labels else column(name)
    return arrays


def _inside(arrays: Mapping[str, NDArray[Any]], part: str) -> dict[str, Any]:
    return {path.removeprefix(f"{part}."): array for path, array in arrays.items() if path.startswith(f"{part}.")}


def _to_read(trace: StepRecord, bank: ScenarioBank) -> dict[str, NDArray[Any]]:
    """Names in place of numbers, for whoever opens the file."""
    g, homes = trace.flows.scenario, trace.flows.net_kw.shape[2]
    ids = np.array(bank.ids)[g]
    return {
        "scenario_id": np.repeat(ids[..., None], homes, -1),
        "home_id": np.array(bank.homes)[g],
    }


def _fingerprint(arrays: Mapping[str, NDArray[Any]]) -> str:
    digest = hashlib.sha256()
    for path in sorted(arrays.keys() - {"decision_ms"}):
        array = arrays[path]
        digest.update(f"{path} {array.dtype} {array.shape}".encode())
        digest.update(np.ascontiguousarray(array).data)
    return digest.hexdigest()


_contract: type[EpisodeStore] = ParquetStore
_states: States = states_of
