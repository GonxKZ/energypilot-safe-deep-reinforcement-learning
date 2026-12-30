"""The same communities moved by CityLearn 3.10.3. It is about a thousand times slower than the kernel, so it only judges."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from citylearn.citylearn import CityLearnEnv  # pyright: ignore[reportMissingTypeStubs]

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.control import Forecaster
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Simulator, Start
from energypilot.judge.schema import write
from energypilot.simulation.batch import BatchSimulator

TINY = 1e-9  # kW, in place of a rated power of zero


class CityLearnSimulator(BatchSimulator):
    """What flows, what stays stored and what the meters read come from CityLearn. The rest is the same code as always.

    That rest is the view, the meter that the inverter follows, the limits and the accounts, which CityLearn does not have
    or counts in another way. During a power cut its meter is read as if there was none, and the cut comes afterwards, as in
    the kernel: its own model of a cut is another one, which also decides for the battery.
    """

    def __init__(self, bank: ScenarioBank, forecaster: Forecaster, copies: int, *, home_limits: bool = False) -> None:
        """``home_limits`` lets CityLearn cut what a home takes over its limit. A good safety layer leaves it nothing to cut."""
        super().__init__(bank, forecaster, copies)
        self._home_limits = home_limits
        self._communities: dict[int, _Community] = {}

    def place(self, copies: Ints, start: Start) -> None:
        super().place(copies, start)
        state = self._state
        for n in copies.tolist():
            with TemporaryDirectory(prefix="energypilot-") as folder:  # CityLearn reads its files only to begin
                self._communities[n] = _Community(
                    write(
                        Path(folder),
                        self._bank,
                        int(state.scenario[n]),
                        int(state.row[n]),
                        state.battery_kwh[n],
                        state.device_kwh[n],
                        home_limits=self._home_limits,
                    )
                )

    def _move(self, copies: Ints, power_kw: Floats) -> tuple[Floats, Floats]:
        state, devices, hours = self._state, self._bank.devices, self._bank.step_hours
        flowed, meter = np.zeros(power_kw.shape), self._demand()
        for n in copies.tolist():
            g, t = state.scenario[n], state.row[n]
            here = devices.plugged[g, t]
            community = self._communities[n]
            community.step(
                power_kw[n, :, 0] / np.maximum(self._bank.batteries.power_kw[g], TINY),
                np.where(here, _share(power_kw[n, :, 1:], devices.import_kw[g], devices.export_kw[g]), 0.0),
            )
            meter[n] = community.net_kwh() / hours
            for b, storage in community.batteries.items():
                state.battery_kwh[n, b] = storage.soc[community.row] * storage.capacity
                state.battery_full_kwh[n, b] = storage.degraded_capacity
                flowed[n, b, 0] = storage.electricity_consumption[community.row] / hours
            for (b, d), (charger, car) in community.chargers.items():
                if here[b, d]:
                    state.device_kwh[n, b, d] = car.soc[community.row] * car.capacity
                    flowed[n, b, 1 + d] = charger.electricity_consumption[community.row] / hours
        return flowed, meter


def _share(power: Floats, most: Floats, least: Floats) -> Floats:
    """The power as CityLearn takes it: a part of what the charger can take, or of what it can give back."""
    return np.where(power > 0, power / np.maximum(most, TINY), np.where(least > 0, power / np.maximum(least, TINY), 0.0))


class _Community:
    """One community inside CityLearn, and the row it has just played."""

    def __init__(self, schema: dict[str, Any]) -> None:
        self._env: Any = CityLearnEnv(schema, interface="entity", offline=True, energy_provenance=False)
        self._env.reset()
        self.row = -1
        cars = {car.name: car.battery for car in self._env.electric_vehicles}
        self.batteries: dict[int, Any] = {
            b: home.electrical_storage for b, home in enumerate(self._env.buildings) if home.electrical_storage.capacity > 0
        }
        self.chargers: dict[tuple[int, int], tuple[Any, Any]] = {}
        for b, home in enumerate(self._env.buildings):
            for charger in home.electric_vehicle_chargers:
                place = charger.charger_id.removeprefix("charger_")
                self.chargers[b, int(place.partition("_")[2])] = charger, cars[f"vehicle_{place}"]

    def step(self, batteries: Floats, devices: Floats) -> None:
        """Play a row with these parts of the rated powers, [B] and [B, D]."""
        actions = {f"building:home_{b}": {"electrical_storage": float(batteries[b])} for b in self.batteries}
        for b, d in self.chargers:
            actions[f"charger:home_{b}/charger_{b}_{d}"] = {"electric_vehicle_storage": float(devices[b, d])}
        self._env.step({"map": actions})
        self.row += 1

    def net_kwh(self) -> Floats:
        return np.array([home.net_electricity_consumption[self.row] for home in self._env.buildings], np.float64)


_simulator: type[Simulator] = CityLearnSimulator
