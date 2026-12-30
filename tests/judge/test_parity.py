"""The kernel against CityLearn, row by row: the same powers have to leave the same energies and the same bill."""

import logging
from dataclasses import dataclass, replace

import numpy as np
import pytest

from energypilot.contracts.arrays import Floats, Ints
from energypilot.contracts.safety import Alarm, Ruling, SafetyCase, SafetyLayer
from energypilot.contracts.scenario import ScenarioBank
from energypilot.contracts.simulation import Flows, StepRecord
from energypilot.judge.simulator import CityLearnSimulator
from energypilot.outcomes.bill import bill
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import CAR, with_batteries, with_devices, with_series, with_session
from tests.contracts.doubles import NoForecast
from tests.contracts.pieces import boxes, community, rule, simulate

ALONE, WITH_DEVICES = 1e-5, 5e-5  # kWh in one row, for a home without and with devices
HOMES_ALONE = (0, 1)  # their devices never come
SESSION = ("plugged", "target_kwh", "reachable_kwh", "declared_rows", "departs")
LOG = logging.getLogger(__name__)


class Dice:
    """Tells the equipment whatever comes out, also more than it can do, and only up to the limit of each home if it is asked to.

    It is a safety layer because what a layer decides reaches the physics as it is. The same draws come after every reset.
    """

    needs_fallback = False
    alarms: tuple[Alarm, ...] = ()

    def __init__(self, bank: ScenarioBank, *, within_the_homes: bool) -> None:
        self._bank = bank
        self._within = within_the_homes

    def reset(self, copies: Ints) -> None:
        self._rng = np.random.default_rng(0)

    def rule(self, case: SafetyCase) -> Ruling:
        view, devices = case.view, self._bank.devices
        g = view.scenario
        # Six hours in and six hours out, so that the batteries reach both ends.
        way = np.where(view.hour_of_day // 6 % 2, 1.0, -1.0)[:, None]
        battery = way * self._rng.uniform(-0.3, 1.2, view.batteries.power_kw.shape) * view.batteries.power_kw
        device = self._rng.uniform(-1.1 * devices.export_kw[g], 1.1 * devices.import_kw[g])
        power = np.concatenate([battery[..., None], device], -1)
        if self._within:
            power = _at_the_limit(power, case)
        still = np.zeros(g.size)
        return Ruling(power_kw=power, distance_kw=still, residual_kw=still, replaced=np.zeros(g.size, np.bool_))

    def observe(self, record: StepRecord) -> None: ...


_layer: type[SafetyLayer] = Dice


def _at_the_limit(power: Floats, case: SafetyCase) -> Floats:
    """Where a home would go over its limit, all that takes something takes less, in equal parts, until it is exactly there."""
    limits, devices = case.limits, case.view.devices
    # A car with less room than the least power of its charger has none within its limits. Asked for more, it still fills up.
    room = (devices.capacity_kwh - devices.stored_kwh) / (devices.efficiency * case.view.step_hours)
    high = limits.unit_high_kw.copy()
    high[..., 1:] = np.where(devices.plugged, np.minimum(devices.import_kw, room), 0.0)
    possible = np.clip(power, limits.unit_low_kw, high)
    taken, given = np.maximum(possible, 0.0).sum(-1), np.minimum(possible, 0.0).sum(-1)
    share = np.clip((limits.home_high_kw - given) / np.maximum(taken, 1e-9), 0.0, 1.0)
    over = taken + given > limits.home_high_kw
    return np.where(over[..., None], np.where(possible > 0.0, possible * share[..., None], possible), power)


def four_homes(*, days: int, step_minutes: int) -> ScenarioBank:
    """Two homes with a battery alone and two with devices. In the last one, the car can also feed the home."""
    bank = community(scenarios=1, homes=4, days=days, step_minutes=step_minutes)
    batteries, devices = bank.batteries, bank.devices
    bank = with_batteries(
        bank,
        capacity_kwh=batteries.capacity_kwh * [1.0, 2.1, 1.0, 1.4],
        efficiency_scale=batteries.efficiency_scale * [1.0, 0.95, 1.03, 1.0],
        start_kwh=batteries.start_kwh * [1.0, 2.1, 1.0, 1.4],
    )
    nobody = np.isin(np.arange(4), HOMES_ALONE)[:, None]
    never = {name: np.where(nobody, 0, getattr(devices, name)).astype(getattr(devices, name).dtype) for name in SESSION}
    export = devices.export_kw.copy()
    export[:, 3, CAR] = 5.0
    return with_devices(bank, arrival_kwh=np.where(nobody, np.nan, devices.arrival_kwh), export_kw=export, **never)


def with_two_more_cars(bank: ScenarioBank) -> ScenarioBank:
    """The first car of the third home leaves and in the very next row there is another one, with much less energy.

    That one leaves two rows before its user said. The next one comes with room for half of the least power of its charger.
    """
    devices, where = bank.devices, (0, 2, CAR)
    leaves, full = int(np.flatnonzero(devices.departs[0, :, 2, CAR])[0]), float(devices.capacity_kwh[where])
    room = float(devices.least_kw[where] * devices.efficiency[where]) * bank.step_hours / 2
    bank = with_session(bank, first=leaves + 1, rows=3, declared=5, arrival=5.0, target=20.0, where=where)
    return with_session(bank, first=leaves + 5, rows=3, arrival=full - room, target=full, where=where)


@dataclass(frozen=True)
class Gaps:
    """The most that both traces differ in one row, in kWh, for the homes without devices and for the others."""

    alone: float
    with_devices: float
    bill: float  # as a part of the bill of the kernel


def gaps(kernel: StepRecord, judge: StepRecord, bank: ScenarioBank) -> Gaps:
    ours, theirs, hours = kernel.flows, judge.flows, bank.step_hours

    def kwh(flows: Flows) -> Floats:
        """Everything that is counted in a home, in kWh: [T, B, quantities]."""
        parts = [
            (flows.net_kw * hours)[..., None],
            flows.unit_kw * hours,
            flows.battery_kwh[..., None],
            flows.battery_full_kwh[..., None],
            flows.device_kwh,
            flows.missing_kwh,
        ]
        return np.concatenate(parts, -1)[:, 0]

    apart = np.abs(kwh(ours) - kwh(theirs)).max((0, 2))
    alone = np.isin(np.arange(apart.size), HOMES_ALONE)
    paid = bill(kernel, bank).sum(), bill(judge, bank).sum()
    return Gaps(float(apart[alone].max()), float(apart[~alone].max()), abs(paid[1] / paid[0] - 1))


def check_all_was_met(trace: StepRecord, bank: ScenarioBank) -> None:
    """Every corner has to appear in the draws: without them the comparison would say little."""
    flows, asked, taken = trace.flows, trace.ruling.power_kw[:, 0, :, 1:], trace.flows.unit_kw[:, 0, :, 1:]
    batteries, devices, least = bank.batteries, bank.devices, bank.devices.least_kw[0]
    reserve = (1 - batteries.usable_fraction) * batteries.capacity_kwh
    plugged = devices.plugged[0, flows.row[:, 0]]
    met = {
        "full": flows.battery_kwh > flows.battery_full_kwh - 1e-6,
        "empty": flows.battery_kwh < reserve + 1e-6,
        "asked for less than the least power": plugged & (asked > 0) & (asked < least),
        "full with less than the least power": (taken > 1e-6) & (taken < least - 1e-6),
        "a car after another": flows.departed[:-1, 0] & ~np.isnan(devices.arrival_kwh[0, flows.row[1:, 0]]),
        "at the limit of the home": np.abs(flows.net_kw - flows.home_import_kw) < 1e-9,
        "energy back from a car": taken < 0,
    }
    assert all(cases.any() for cases in met.values()), {name: int(cases.sum()) for name, cases in met.items()}
    assert (flows.net_kw < flows.home_import_kw + 1e-9).all(), "CityLearn would cut a home that the kernel lets go on"


@pytest.mark.parametrize(("days", "step_minutes"), [(9, 60), (3, 15)])
def test_the_same_powers_leave_the_same_energies(days: int, step_minutes: int) -> None:
    bank = with_two_more_cars(four_homes(days=days, step_minutes=step_minutes))
    dice = Dice(bank, within_the_homes=True)

    kernel = run_episodes(simulate(bank), rule("idle"), dice)
    judge = run_episodes(CityLearnSimulator(bank, NoForecast(), 1, home_limits=True), rule("idle"), dice)

    check_all_was_met(kernel, bank)
    found = gaps(kernel, judge, bank)
    assert found.alone < ALONE
    assert found.with_devices < WITH_DEVICES
    assert found.bill < 1e-4


def test_citylearn_cuts_what_a_home_takes_over_its_limit() -> None:
    """If it did not, that nothing changes for the powers inside the limits would prove nothing."""
    bank = four_homes(days=2, step_minutes=60)
    dice = Dice(bank, within_the_homes=False)

    free = run_episodes(CityLearnSimulator(bank, NoForecast(), 1), rule("idle"), dice).flows
    cut = run_episodes(CityLearnSimulator(bank, NoForecast(), 1, home_limits=True), rule("idle"), dice).flows

    beyond = free.net_kw > free.home_import_kw + 0.1
    assert beyond.any()
    assert (cut.net_kw <= cut.home_import_kw + 1e-3).all()


def test_the_same_control_and_layer_work_on_both() -> None:
    bank = community(scenarios=2, homes=2, days=2, home_import_kw=None)

    kernel = run_episodes(simulate(bank), rule("self-consumption"), boxes())
    judge = run_episodes(CityLearnSimulator(bank, NoForecast(), 2), rule("self-consumption"), boxes())

    assert kernel.requested_kw == pytest.approx(judge.requested_kw, abs=1e-4)
    assert kernel.flows.net_kw == pytest.approx(judge.flows.net_kw, abs=1e-4)
    assert bill(judge, bank) == pytest.approx(bill(kernel, bank), rel=1e-4)


def test_scenarios_of_different_length_and_homes_without_a_battery() -> None:
    bank = community(scenarios=2, homes=2, days=2)
    one = np.array([[1.0, 0.0]])
    fleet = bank.batteries
    none = {name: getattr(fleet, name) * one for name in ("capacity_kwh", "power_kw", "start_kwh")}
    bank = with_batteries(bank, **none)
    bank = replace(bank, last_row=bank.last_row - [20, 0])

    kernel = run_episodes(simulate(bank), rule("self-consumption"), boxes()).flows
    judge = run_episodes(CityLearnSimulator(bank, NoForecast(), 2), rule("self-consumption"), boxes()).flows

    assert judge.live.sum(0).tolist() == [28, 48]
    assert judge.row.tolist() == kernel.row.tolist()
    assert judge.net_kw == pytest.approx(kernel.net_kw, abs=1e-4)
    assert (judge.battery_kwh[..., 1] == 0).all()


def test_during_a_cut_nothing_is_bought_from_citylearn_either() -> None:
    bank = community(scenarios=1, homes=2, days=1)
    up = bank.series.grid_up.copy()
    up[:, 40:43] = False
    bank = with_series(bank, grid_up=up)

    kernel = run_episodes(simulate(bank), rule("self-consumption"), boxes()).flows
    judge = run_episodes(CityLearnSimulator(bank, NoForecast(), 1), rule("self-consumption"), boxes()).flows

    assert (judge.net_kw[16:19] == 0).all()
    assert judge.unserved_kwh.sum() > 0
    assert judge.unserved_kwh == pytest.approx(kernel.unserved_kwh, abs=1e-4)


@pytest.mark.slow
def test_a_whole_year() -> None:
    bank = with_two_more_cars(four_homes(days=363, step_minutes=60))
    dice = Dice(bank, within_the_homes=True)

    kernel = run_episodes(simulate(bank), rule("idle"), dice)
    judge = run_episodes(CityLearnSimulator(bank, NoForecast(), 1, home_limits=True), rule("idle"), dice)

    check_all_was_met(kernel, bank)
    found = gaps(kernel, judge, bank)
    LOG.info("%d rows of %d homes: %s", kernel.flows.row.shape[0], len(bank.homes[0]), found)
    assert found.alone < ALONE
    assert found.with_devices < WITH_DEVICES
    assert found.bill < 1e-4
