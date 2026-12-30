"""What a policy sees: every number by hand, and the same ones whichever way they are reached."""

from collections.abc import Sequence
from dataclasses import replace
from math import cos, inf, nan, pi, sin
from typing import Any

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch import Tensor

from energypilot.contracts.arrays import Floats, Floats32, Ints
from energypilot.contracts.control import View
from energypilot.contracts.scenario import Faults, ScenarioBank
from energypilot.contracts.simulation import Start
from energypilot.environment.observation import LOST, Features, HomeObserver, ObservationSettings, Scales
from energypilot.environment.states import states_of
from energypilot.environment.statistics import fact_table, fit_scales
from energypilot.environment.types import StateBatch
from energypilot.forecasting.persistence import Persistence
from energypilot.simulation.episode import run_episodes
from tests.contracts.banks import still_bank, with_batteries, with_series, with_session
from tests.contracts.futures import moments, other_future
from tests.contracts.pieces import boxes, community, rule, simulate, started

KINDS = ("car", "appliance")
UNITS = (0, 1, 2)
USUAL = ObservationSettings()
VARIANTS = {
    "usual": USUAL,
    "without forecast": ObservationSettings(forecast=False),
    "without community": ObservationSettings(community=False),
    "with history": ObservationSettings(history=True),
    "not normalized": ObservationSettings(normalize=False),
}


def plain(features: Features) -> Scales:
    """Statistics that change nothing, to read the numbers as they are: mean 0, deviation 1 and an endless range."""
    count = len(features.names)
    return Scales(
        bank="none",
        split="synthetic",
        fingerprint="0" * 64,
        names=features.names,
        mean=(0.0,) * count,
        deviation=(1.0,) * count,
        low=(-1e6,) * count,
        high=(1e6,) * count,
    )


def observer_of(bank: ScenarioBank, settings: ObservationSettings = USUAL, scales: Scales | None = None) -> HomeObserver:
    features = Features(settings, bank.devices.kind)
    table = fact_table(bank, Persistence(bank), features)
    return HomeObserver(features, scales or plain(features), UNITS, table=table)


def by_name(names: Sequence[str], home: Tensor) -> dict[str, float]:
    return dict(zip(names, home.numpy().tolist(), strict=True))


def seen(view: View, settings: ObservationSettings = USUAL) -> list[dict[str, float]]:
    """The observation of every home of the first copy, by the name of its numbers and before any statistics."""
    features = Features(settings, KINDS)
    observer = HomeObserver(features, plain(features), UNITS)
    return [by_name(features.names, home) for home in observer.look(view)[0]]


def busy_bank() -> ScenarioBank:
    """Two homes in which every series has its own number in every hour, a car in the first and an appliance in the second."""
    hours = np.arange(72.0)
    bank = with_series(
        still_bank(homes=2),
        load_kw=np.stack([hours / 10, 7 - hours / 20], -1),
        pv_kw=np.stack([hours / 40, hours / 50], -1),
        outdoor_c=hours - 20,
        co2_kg=hours / 100,
        buy=0.1 + hours / 200,
        sell=0.05,
        home_import_kw=np.array([9.0, 12.0]),
        community_import_kw=20.0,
    )
    bank = replace(bank, peak_price=np.array([4.81]), peak_floor_kw=np.array([2.5]), peak_share=np.array([0.5]))
    bank = with_session(bank, first=24, rows=6, arrival=12.0, target=30.0)
    return with_session(bank, first=26, rows=3, arrival=0.0, target=1.5, where=(0, 1, 1))


def test_the_57_numbers_by_hand() -> None:
    """At two in the morning of a Thursday, ten days into the year."""
    bank = busy_bank()
    bank = with_series(bank, day_of_week=3, day_of_year=11, period_rows_left=100)
    simulator = simulate(bank)
    battery = np.array([[4.0, 9.0]])
    start = Start(scenario=np.array([0]), row=np.array([26]), battery_kwh=battery, peak_kw=np.array([[4.0, 1.0]]))
    simulator.place(np.array([0]), start)
    simulator.state.battery_full_kwh[0, 0] = 8.0

    one, other = seen(simulator.view())

    # Row 26 begins at two. What was measured is row 25; the forecast is the day before, from row 2 to row 26, and repeats.
    ahead = np.r_[2:26, 2] / 10
    mean_price = 0.1 + np.arange(27, 51).mean() / 200
    expected = {
        "hour_sin": sin(2 * pi * 2 / 24),
        "hour_cos": cos(2 * pi * 2 / 24),
        "year_sin": sin(2 * pi * 10 / 365.25),
        "year_cos": cos(2 * pi * 10 / 365.25),
        "weekend": 0.0,
        "price_now": (0.1 + 26 / 200 - mean_price) / 0.25,
        "price_hour_1": (0.1 + 27 / 200 - mean_price) / 0.25,
        "price_hour_2": (0.1 + 28 / 200 - mean_price) / 0.25,
        "price_hour_3": (0.1 + 29 / 200 - mean_price) / 0.25,
        "price_hours_4_6": (0.1 + 31 / 200 - mean_price) / 0.25,
        "price_hours_7_12": (0.1 + 35.5 / 200 - mean_price) / 0.25,
        "price_hours_13_24": (0.1 + 44.5 / 200 - mean_price) / 0.25,
        "price_mean": mean_price / 0.25,
        "price_sell": 0.05 / 0.25,
        "co2_last": 0.25 / 0.25,
        "co2_ahead": np.r_[3:26, 2].mean() / 100 / 0.25,
        "load_last": 2.5 / 5,
        "sun_last": 0.625 / 5,
        "outdoor_last": 5.0 / 10,
        "load_now": ahead[0] / 5,
        "load_hour_1": ahead[1] / 5,
        "load_hour_2": ahead[2] / 5,
        "load_hour_3": ahead[3] / 5,
        "load_hours_4_6": ahead[4:7].mean() / 5,
        "load_hours_7_12": ahead[7:13].mean() / 5,
        "load_hours_13_24": ahead[13:25].mean() / 5,
        "sun_now": ahead[0] / 4 / 5,
        "sun_hour_1": ahead[1] / 4 / 5,
        "sun_hour_2": ahead[2] / 4 / 5,
        "sun_hour_3": ahead[3] / 4 / 5,
        "sun_hours_4_6": ahead[4:7].mean() / 4 / 5,
        "sun_hours_7_12": ahead[7:13].mean() / 4 / 5,
        "sun_hours_13_24": ahead[13:25].mean() / 4 / 5,
        "home_room": (9.0 - 2.5 + 0.625) / 5,
        "community_room": (20.0 - (2.5 - 0.625) - (5.75 - 0.5)) / 2 / 5,
        "period_hours_left": 100 / 168,
        "peak_cost": 4.81 * 0.5 / 5,
        "home_meter_lost": 0.0,
        "community_meter_lost": 0.0,
        "outdoor_lost": 0.0,
        "co2_lost": 0.0,
        "net_last": (2.5 - 0.625) / 5,
        "community_net_last": (2.5 - 0.625 + 5.75 - 0.5) / 2 / 5,
        "peak": 4.0 / 5,
        "battery_charge": 4.0 / 8,
        "battery_size": 8.0 / 10,
        "battery_speed": 5.0 / 8,
        # It has been charging flat out for two hours: 5.6 kWh each.
        "car_here": 1.0,
        "car_charge": 23.2 / 40,
        "car_lacking": 6.8 / 10,
        "car_hours_left": 4 / 24,
        "car_power_needed": 6.8 / (0.8 * 4) / 5,
        "appliance_here": 0.0,
        "appliance_charge": 0.0,
        "appliance_lacking": 0.0,
        "appliance_hours_left": 0.0,
        "appliance_power_needed": 0.0,
    }
    assert len(expected) == 57
    assert one == pytest.approx(expected, abs=1e-6)
    assert other["load_last"] == pytest.approx(5.75 / 5)
    assert other["peak"] == pytest.approx(2.5 / 5)  # what is paid in any case is as high as nothing
    assert other["battery_charge"] == pytest.approx(0.9)
    assert (other["car_here"], other["appliance_here"]) == (0.0, 1.0)
    assert other["appliance_power_needed"] == pytest.approx(1.5 / 3 / 5)
    assert other["community_net_last"] == pytest.approx(one["community_net_last"])


def test_what_does_not_fit_in_the_time_left_needs_no_more_than_the_charger_has() -> None:
    bank = with_session(still_bank(), first=24, rows=1, arrival=1.0, target=40.0)

    (home,) = seen(started(bank).view())

    assert home["car_power_needed"] == pytest.approx(7.0 / 5)


def test_the_weekend_is_saturday_and_sunday() -> None:
    days = [seen(started(with_series(still_bank(), day_of_week=day)).view())[0]["weekend"] for day in range(7)]

    assert days == [0, 0, 0, 0, 0, 1, 1]


def test_a_billing_period_counts_up_to_a_week() -> None:
    """A week of training never sees a whole month ahead, and an evaluation does."""
    rows_left = (1, 168, 169, 700)

    hours = [seen(started(with_series(still_bank(), period_rows_left=n)).view())[0]["period_hours_left"] for n in rows_left]

    assert hours == pytest.approx([1 / 168, 1.0, 1.0, 1.0])


def test_each_variant_has_its_names() -> None:
    names = {variant: Features(settings, KINDS).names for variant, settings in VARIANTS.items()}
    usual = set(names["usual"])

    assert {variant: len(of) for variant, of in names.items()} == {
        "usual": 57,
        "without forecast": 43,
        "without community": 54,
        "with history": 105,
        "not normalized": 57,
    }
    assert all(len(set(of)) == len(of) for of in names.values())
    assert usual - set(names["without forecast"]) == {
        f"{what}_{when}"
        for what in ("load", "sun")
        for when in ("now", "hour_1", "hour_2", "hour_3", "hours_4_6", "hours_7_12", "hours_13_24")
    }
    assert usual - set(names["without community"]) == {"community_room", "community_net_last", "community_meter_lost"}
    assert set(names["with history"]) - usual == {f"{what}_{k}_hours_ago" for what in ("load", "sun") for k in range(1, 25)}


@pytest.mark.parametrize("step_hours", [1.0, 0.25])
def test_the_history_goes_hour_by_hour(step_hours: float) -> None:
    hours = np.floor(np.arange(72 / step_hours) * step_hours)
    bank = with_series(still_bank(rows=round(24 / step_hours), step_hours=step_hours), load_kw=hours[:, None])

    (home,) = seen(started(bank).view(), VARIANTS["with history"])

    assert [home[f"load_{k}_hours_ago"] for k in (24, 23, 1)] == pytest.approx([0.0, 1 / 5, 23 / 5])


def test_the_history_needs_a_view_that_brings_it() -> None:
    view = replace(started(still_bank()).view(), history=None)

    with pytest.raises(ValueError, match="24 hours"):
        seen(view, VARIANTS["with history"])


@pytest.mark.parametrize("variant", ["usual", "with history"])
def test_no_number_changes_with_what_has_not_happened_yet(variant: str) -> None:
    """Every scenario stops at another hour, and from there on nothing is the same in the second bank."""
    bank = community()
    cut = moments(bank)

    def numbers(bank: ScenarioBank) -> tuple[Ints, Floats32]:
        trace = run_episodes(simulate(bank), rule("self-consumption"), boxes())
        return trace.flows.row, observer_of(bank, VARIANTS[variant]).encode(states_of(trace, bank))[:-1].numpy()

    (rows, one), (_, other) = numbers(bank), numbers(other_future(bank, cut))

    assert np.array_equal(one[rows <= cut], other[rows <= cut])
    assert (np.abs(one - other).max((-1, -2))[rows == cut + 1] > 0.01).all()


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("step_minutes", [60, 15])
def test_table_view_and_record_give_the_same_numbers(variant: str, step_minutes: int) -> None:
    """The three ways: to learn, to decide and to learn from what others did."""
    bank = community(scenarios=3, homes=2, days=2, step_minutes=step_minutes)
    bank = replace(bank, last_row=bank.last_row - [0, 5, 0])
    settings, forecaster = VARIANTS[variant], Persistence(bank)
    features = Features(settings, bank.devices.kind)
    observer = observer_of(bank, settings, fit_scales(bank, forecaster, features))
    simulator, control, layer = simulate(bank), rule("self-consumption"), boxes()

    trace = run_episodes(simulator, control, layer)
    of_the_record = observer.encode(states_of(trace, bank))
    simulator.place(np.arange(3), Start(scenario=np.arange(3)))
    for t in range(trace.flows.row.shape[0]):
        view = simulator.view()
        looked = observer.look(view)
        assert looked.shape == (3, 2, len(features.names))
        torch.testing.assert_close(looked, observer.encode(StateBatch.of(simulator.state)), rtol=0, atol=1e-6)
        torch.testing.assert_close(looked, of_the_record[t], rtol=0, atol=1e-6)
        order = control.act(view)
        simulator.advance(order, trace.ruling.power_kw[t])
    torch.testing.assert_close(observer.look(simulator.view()), of_the_record[-1], rtol=0, atol=1e-6)
    assert torch.isfinite(of_the_record).all()


def constant(step_hours: float) -> ScenarioBank:
    """Nothing changes from one hour to the next, but there are many different numbers. The car lacks 8 kWh and has 6 hours."""
    bank = still_bank(homes=2, rows=round(24 / step_hours), step_hours=step_hours)
    bank = with_series(
        bank,
        load_kw=1.3,
        pv_kw=0.4,
        co2_kg=0.3,
        buy=0.31,
        sell=0.07,
        home_import_kw=5.75,
        community_import_kw=14.0,
        period_rows_left=round(72 / step_hours),
    )
    return with_session(bank, first=round(24 / step_hours), rows=round(6 / step_hours), arrival=20.0, target=28.0)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_the_same_constant_hour_looks_the_same_every_quarter(variant: str) -> None:
    by_hours, by_quarters = (seen(started(constant(step)).view(), VARIANTS[variant]) for step in (1.0, 0.25))

    assert by_quarters[0] == pytest.approx(by_hours[0], abs=1e-6)
    assert by_quarters[1] == pytest.approx(by_hours[1], abs=1e-6)
    assert by_hours[0]["load_last"] == pytest.approx(1.3 / 5)


def trained(settings: ObservationSettings = USUAL) -> tuple[ScenarioBank, HomeObserver]:
    bank = community(scenarios=4, homes=2, days=3)
    features = Features(settings, bank.devices.kind)
    return bank, observer_of(bank, settings, fit_scales(bank, Persistence(bank), features))


def without(view: View, **lost: Any) -> View:
    """The same view with some measurements that did not arrive: ``lost`` has the homes of each one, or True for all."""
    changes: dict[str, Floats] = {}
    for name, homes in lost.items():
        values = getattr(view, name).copy()
        values[..., homes if homes is not True else slice(None)] = nan
        changes[name] = values
    return replace(view, **changes)


def test_a_lost_meter_leaves_the_mean_and_lights_its_mask() -> None:
    bank, observer = trained()
    view = started(bank).view()
    whole = observer.look(view)
    names = observer.names

    broken = observer.look(without(view, last_load_kw=[0], last_pv_kw=[0], last_net_kw=[0]))

    changed = {name for name, one, other in zip(names, whole[0, 0], broken[0, 0], strict=True) if one != other}
    assert changed <= {"load_last", "sun_last", "net_last", "home_room", "community_room", "community_net_last"} | set(LOST)
    of_the_home, of_the_neighbour = by_name(names, broken[0, 0]), by_name(names, broken[0, 1])
    for name in ("load_last", "sun_last", "net_last", "home_room", "community_room", "community_net_last"):
        assert of_the_home[name] == 0.0, name  # normalized, the mean is zero
    assert (of_the_home["home_meter_lost"], of_the_home["community_meter_lost"]) == (1.0, 1.0)
    assert (of_the_neighbour["home_meter_lost"], of_the_neighbour["community_meter_lost"]) == (0.0, 1.0)
    assert of_the_neighbour["net_last"] == whole[0, 1, names.index("net_last")]
    assert of_the_neighbour["community_net_last"] == 0.0


def test_a_lost_weather_station_and_a_lost_carbon_signal_have_their_own_masks() -> None:
    bank, observer = trained(VARIANTS["not normalized"])
    view = started(bank).view()

    broken = observer.look(without(view, last_outdoor_c=True, last_co2_kg=True))

    home, mean = by_name(observer.names, broken[0, 0]), dict(zip(observer.names, observer.scales.mean, strict=True))
    assert (home["outdoor_lost"], home["co2_lost"]) == (1.0, 1.0)
    assert (home["outdoor_last"], home["co2_last"]) == pytest.approx((mean["outdoor_last"], mean["co2_last"]))


def test_a_stored_state_does_not_tell_what_the_meter_could_not() -> None:
    """The simulator always knows the net power. If the meter was lost, whoever learns must not find it there."""
    bank = community(scenarios=1, homes=2, days=1)
    lost = with_series(bank, load_kw=bank.series.load_kw.copy(), pv_kw=bank.series.pv_kw.copy())
    lost.series.load_kw[0, 25, 0] = lost.series.pv_kw[0, 25, 0] = nan
    features = Features(USUAL, bank.devices.kind)
    observer = HomeObserver(features, plain(features), UNITS, table=fact_table(lost, Persistence(bank), features))
    state = StateBatch(
        scenario=torch.tensor([0]),
        row=torch.tensor([26]),
        battery_kwh=torch.full((1, 2), 3.0),
        battery_full_kwh=torch.full((1, 2), 6.0),
        device_kwh=torch.zeros((1, 2, 2)),
        net_kw=torch.tensor([[4.0, 2.0]]),
        peak_kw=torch.zeros((1, 2)),
    )

    home, neighbour = (by_name(observer.names, one) for one in observer.encode(state)[0])

    assert (home["net_last"], neighbour["net_last"]) == pytest.approx((0.0, 2.0 / 5))
    assert home["community_net_last"] == neighbour["community_net_last"] == 0.0


def test_a_stopped_meter_cannot_be_rebuilt_from_a_stored_state() -> None:
    bank = still_bank()
    no, rows = np.zeros((1, 72, 1), np.bool_), np.zeros((1, 72, 1), np.int64)
    stopped = no.copy()
    stopped[0, 30, 0] = True
    faults = Faults(
        meter_lost=no, meter_frozen=stopped, order_held=no, order_delay=rows, battery_out=no, price_bias=np.ones((1, 72))
    )

    with pytest.raises(ValueError, match="repeat an old reading"):
        fact_table(replace(bank, faults=faults), Persistence(bank), Features(USUAL, bank.devices.kind))


def test_without_a_table_an_observer_can_only_look() -> None:
    bank, observer = trained()
    decides = HomeObserver(Features(USUAL, bank.devices.kind), observer.scales, UNITS)
    simulator = started(bank)

    torch.testing.assert_close(decides.look(simulator.view()), observer.encode(StateBatch.of(simulator.state)))
    with pytest.raises(ValueError, match="no table"):
        decides.encode(StateBatch.of(simulator.state))


def test_only_what_can_move_something_is_active() -> None:
    bank = with_batteries(still_bank(homes=2), capacity_kwh=np.array([[10.0, 0.0]]), power_kw=np.array([[5.0, 0.0]]))
    bank = with_session(bank, first=24, rows=2, arrival=1.0, target=9.0, where=(0, 1, 0))
    features = Features(USUAL, bank.devices.kind)
    table = fact_table(bank, Persistence(bank), features)
    simulator = started(bank)

    of_a_floor = HomeObserver(features, plain(features), (0, 1, 2), table=table).active(StateBatch.of(simulator.state))
    of_a_band = HomeObserver(features, plain(features), (0, 0, 1, 2), table=table).active(StateBatch.of(simulator.state))

    assert of_a_floor.numpy().tolist() == [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
    assert of_a_band.numpy().tolist() == [[[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]]


def test_without_limits_the_observation_is_finite_and_not_new() -> None:
    bank, observer = trained()
    endless = with_series(bank, home_import_kw=inf, community_import_kw=inf)
    names = observer.names
    simulator = started(endless)

    looked = observer.look(simulator.view())
    encoded = observer_of(endless, USUAL, observer.scales).encode(StateBatch.of(simulator.state))

    assert torch.isfinite(looked).all()
    torch.testing.assert_close(looked, encoded)
    for name in ("home_room", "community_room"):
        i = names.index(name)
        most = (observer.scales.high[i] - observer.scales.mean[i]) / observer.scales.deviation[i]
        assert looked[..., i].numpy() == pytest.approx(most, abs=1e-5)
    assert (observer.outside(looked) == 0).all()


def test_outside_counts_what_goes_beyond_all_that_was_seen() -> None:
    bank, observer = trained()
    simulator = started(bank)
    view = simulator.view()
    at_home = observer.outside(observer.look(view))

    far = observer.outside(observer.look(replace(view, last_outdoor_c=view.last_outdoor_c + 60)))
    farther = observer.outside(observer.look(replace(view, last_outdoor_c=view.last_outdoor_c + 60, sell=view.sell - 5)))

    assert at_home.shape == (4, 2)
    assert (at_home == 0).all()
    assert far.numpy() == pytest.approx(1 / 57)
    assert farther.numpy() == pytest.approx(2 / 57)


def test_a_battery_worn_for_a_year_is_not_a_new_one() -> None:
    """With the usual rule, one of 6.4 kWh loses up to 0.15 in a year, and hardly anything in the days it was learned from."""
    bank, observer = trained()
    simulator = started(bank)
    simulator.state.battery_full_kwh[:] -= 0.15

    assert (observer.outside(observer.look(simulator.view())) == 0).all()

    simulator.state.battery_full_kwh[:] -= 2.0
    assert (observer.outside(observer.look(simulator.view())) > 0).all()


def test_scales_of_another_observation_are_refused() -> None:
    _, observer = trained()
    names = observer.names
    changed = observer.scales.model_copy(update={"names": (names[1], names[0], *names[2:])})

    with pytest.raises(ValueError, match="load_now"):
        HomeObserver(Features(VARIANTS["without forecast"], KINDS), observer.scales, UNITS)
    with pytest.raises(ValueError, match="the order"):
        HomeObserver(Features(USUAL, KINDS), changed, UNITS)


@pytest.mark.parametrize(
    ("change", "reason"),
    [({"mean": (0.0,)}, "needs its mean"), ({"deviation": (0.04,) + (1.0,) * 56}, "a deviation under 0.05")],
)
def test_scales_that_would_spoil_an_observation_cannot_exist(change: dict[str, Any], reason: str) -> None:
    good = plain(Features(USUAL, KINDS)).model_dump()

    with pytest.raises(ValidationError, match=reason):
        Scales(**(good | change))
