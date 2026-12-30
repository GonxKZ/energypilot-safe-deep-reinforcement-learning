"""The cars: how big they are, when they come and how much they want, from the reports of the source."""

import pytest

from energypilot.scenarios._sessions import cars
from energypilot.scenarios._splits import Part, car_users
from energypilot.scenarios._stays import Calendar
from energypilot.sources.base import Download
from tests.scenarios.by_hand import EFFICIENCY, impossible, read_users, stays
from tests.scenarios.conftest import Data
from tests.scenarios.invented import PARTS, UNKNOWN_CARS

YEAR = Calendar(day_of_year=213, day_of_week=0, first_row=1, rows=8760)

REPORTS = """\
"location";"user_id";"session_id";"plugin_time";"plugout_time";"connection_time";"energy_session"
"A";"big";"1";2022-08-01 17:30:00;2022-08-02 07:10:00;13,66667;20
"A";"big";"2";2022-08-02 17:00:00;2022-08-02 19:00:00;2;57,9
"A";"small";"3";2022-08-01 09:30:00;2022-08-01 12:00:00;2,5;4
"A";"small";"4";2022-08-03 09:30:00;NA;NA;4
"A";"unknown";"5";2022-08-01 09:30:00;2022-08-01 12:00:00;2,5;4
"""
SIZES = """\
"user_id";"charging_power";"battery_capacity"
"big";11,04;50
"tiny";0,9;10
"unknown";NA;NA
"small";3,6;20,5
"""


@pytest.fixture
def few(monkeypatch: pytest.MonkeyPatch) -> None:
    """A source with three users. One charges faster than a home can, and nobody knows what another one has."""
    texts = {"Dataset1_charging_reports.csv": REPORTS, "Dataset2_user_predictions.csv": SIZES}

    def read(_: Download, path: str) -> bytes:
        return texts[path].encode()

    monkeypatch.setattr(Download, "read", read)


@pytest.mark.usefixtures("few")
def test_a_car_brings_what_it_lacks_to_leave_with_four_fifths() -> None:
    (big,) = cars(["big"], YEAR)

    assert (big.name, big.capacity_kwh, big.efficiency) == ("big", 50.0, 0.95)
    assert (big.import_kw, big.least_kw, big.export_kw) == (7.4, 1.4, 0.0)  # it says 11.04
    assert big.first.tolist() == [1 + 18, 1 + 24 + 17]
    assert big.rows.tolist() == [13, 2]
    assert big.target_kwh.tolist() == [40.0, 40.0]
    assert big.arrival_kwh == pytest.approx([40 - 20 * 0.95, 2.5])  # the second one took more than it can lack


@pytest.mark.usefixtures("few")
def test_a_car_that_nobody_knows_is_left_out_and_so_is_a_stay_without_an_end() -> None:
    found = cars(["small", "unknown", "big"], YEAR)

    assert [car.name for car in found] == ["small", "big"]
    assert (found[0].import_kw, found[0].capacity_kwh) == (3.6, 20.5)
    assert found[0].first.tolist() == [1 + 10]


@pytest.mark.usefixtures("few")
@pytest.mark.parametrize(("asked", "given"), [(3.0, [3.0, 3.0]), (20.0, [3.6, 7.4])])
def test_a_car_gives_back_at_most_what_its_charger_moves(asked: float, given: list[float]) -> None:
    assert [car.export_kw for car in cars(["small", "big"], YEAR, export_kw=asked)] == given


@pytest.mark.parametrize("part", PARTS)
def test_every_stay_is_the_one_worked_out_apart(data: Data, part: Part) -> None:
    users = read_users()

    found = {car.name: car for car in cars(car_users(part), YEAR)}

    assert set(found) == set(car_users(part)) - UNKNOWN_CARS
    for name, car in found.items():
        apart = stays(users[name])
        assert list(zip(car.first.tolist(), car.rows.tolist(), strict=True)) == [(stay.first, stay.rows) for stay in apart], name
        assert car.arrival_kwh == pytest.approx([stay.arrival_kwh for stay in apart])
        assert car.target_kwh == pytest.approx([stay.target_kwh for stay in apart])


@pytest.mark.parametrize(("part", "known", "faster"), [("train", 76, 12), ("validation", 26, 4), ("test", 25, 3)])
def test_a_charger_has_the_power_that_the_source_says_up_to_that_of_a_home(
    data: Data, part: Part, known: int, faster: int
) -> None:
    users = read_users()

    found = cars(car_users(part), YEAR)

    assert len(found) == known
    assert all(car.least_kw == 1.4 <= car.import_kw == min(users[car.name].power_kw or 0.0, 7.4) for car in found)
    if data.real:
        assert sum(car.import_kw == 7.4 for car in found) == faster


@pytest.mark.integration
@pytest.mark.usefixtures("published")
def test_the_four_users_of_the_study() -> None:
    """The first ones by name with a year and 150 reports. With the rules of the study they had 865 stays, and 8.6 % of them
    could not be fulfilled. Here nobody comes twice as often in the months that have reports of two years.
    """
    users = read_users()
    long = [
        name
        for name, user in sorted(users.items())
        if user.capacity_kwh and len(user.reports) >= 150 and (max(user.reports)[0] - min(user.reports)[0]).days >= 365
    ][:4]
    of_the_study = {name: stays(users[name], as_the_study=True) for name in long}
    assert sum(map(len, of_the_study.values())) == 865
    assert sum(impossible(of_the_study[name], users[name].power_kw or 0.0) for name in long) == 74

    found = cars(long, YEAR)

    assert sum(car.first.size for car in found) == 801
    lacking = [car.target_kwh - car.arrival_kwh - car.rows * car.import_kw * EFFICIENCY for car in found]
    assert sum(int((missing > 1e-6).sum()) for missing in lacking) == 78  # 72 with the power of the source, but a home has 7.4 kW
