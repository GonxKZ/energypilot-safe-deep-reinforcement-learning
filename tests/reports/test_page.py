"""The page can be read without a network, without seeing it and without telling its colours apart."""

import re
from itertools import pairwise
from pathlib import Path

import polars as pl
import pytest

from energypilot.reports import ReportError
from energypilot.reports._words import MINUS, number
from energypilot.reports.page import page
from energypilot.reports.run import read_run
from tests.reports.reader import Element, read
from tests.reports.results import PLAN, REFERENCE, scores, write_run


@pytest.fixture(scope="module")
def alone(tmp_path_factory: pytest.TempPathFactory) -> Element:
    """The page of a single run."""
    return read(page("How to charge a car", [read_run(write_run(tmp_path_factory.mktemp("run") / "usual"))]))


@pytest.fixture(scope="module")
def several(tmp_path_factory: pytest.TempPathFactory) -> Element:
    """The page of three runs, in which the agent goes from winning to not complying."""
    folder = tmp_path_factory.mktemp("runs")
    dearer = scores().with_columns(
        value=pl.when(method="agent", metric="cost").then(pl.col("value") + 20).otherwise("value"),
    )
    failing = scores().with_columns(value=pl.when(method="agent", metric="excess_kwh").then(0.1).otherwise("value"))
    runs = [
        write_run(folder / "usual"),
        write_run(folder / "dear", title="Dear energy", rows=dearer),
        write_run(folder / "crowd", title="More cars", rows=failing),
    ]
    return read(page("Three conditions", [read_run(run) for run in runs]))


def headings(document: Element) -> list[tuple[int, str]]:
    return [(int(one.name[1]), one.text()) for one in document.all("h1", "h2", "h3", "h4")]


def rows(table: Element) -> list[list[str]]:
    return [[cell.text() for cell in row.all("th", "td")] for row in table.one("tbody").all("tr")]


def table_of(document: Element, caption: str) -> Element:
    (table,) = [one for one in document.all("table") if caption in one.one("caption").text()]
    return table


@pytest.mark.parametrize("which", ["alone", "several"])
class TestAnybodyCanRead:
    def test_it_tells_its_language_its_title_and_its_width(self, which: str, request: pytest.FixtureRequest) -> None:
        document: Element = request.getfixturevalue(which)

        assert document.one("html").attributes["lang"] == "es"
        assert document.one("head").one("title").text() == document.one("h1").text()
        named = {meta.attributes.get("name"): meta.attributes.get("content") for meta in document.all("meta")}
        assert named["viewport"] == "width=device-width, initial-scale=1"
        assert named["color-scheme"] == "light dark"

    def test_the_headings_go_down_one_step_at_a_time(self, which: str, request: pytest.FixtureRequest) -> None:
        levels = [level for level, _ in headings(request.getfixturevalue(which))]

        assert levels[0] == 1
        assert levels.count(1) == 1
        assert all(later <= before + 1 for before, later in pairwise(levels))

    def test_every_chart_is_told_in_words_and_has_its_table(self, which: str, request: pytest.FixtureRequest) -> None:
        document: Element = request.getfixturevalue(which)
        charts = [one for one in document.all("svg") if one.attributes.get("aria-hidden") != "true"]

        assert len(charts) >= 5
        for chart in charts:
            assert chart.attributes["role"] == "img"
            assert len(chart.attributes["aria-label"]) > 60
        for figure in document.all("figure"):
            assert len(figure.all("svg")) >= 1
            assert len(figure.all("table")) == 1

    def test_every_table_has_a_caption_and_its_headers(self, which: str, request: pytest.FixtureRequest) -> None:
        for table in request.getfixturevalue(which).all("table"):
            assert table.one("caption").text()
            headers = table.all("th")
            assert {one.attributes["scope"] for one in headers} == {"col", "row"}
            wide = len(table.one("thead").all("th"))
            assert all(len(row.all("th", "td")) == wide for row in table.one("tbody").all("tr"))

    def test_what_is_wider_than_the_screen_can_be_moved_with_the_keyboard(
        self, which: str, request: pytest.FixtureRequest
    ) -> None:
        document: Element = request.getfixturevalue(which)
        regions = document.by_class("wide")

        assert len(regions) == len(document.all("table"))
        assert all(one.attributes["tabindex"] == "0" for one in regions)
        names = [one.attributes["aria-label"] for one in regions]
        assert len(set(names)) == len(names)

    def test_it_asks_nothing_of_the_network(self, which: str, request: pytest.FixtureRequest) -> None:
        document: Element = request.getfixturevalue(which)

        assert document.all("script", "link", "img", "iframe", "object", "use", "image", "form", "base") == []
        assert [one for one in document.all() if {"src", "srcset", "action", "style"} & one.attributes.keys()] == []
        assert all(one.attributes["href"].startswith("#") for one in document.all("a"))
        style = document.one("style").text()
        assert not re.search(r"url\(|@import|@font-face|//", style)

    def test_no_identifier_is_repeated_and_every_link_leads_somewhere(self, which: str, request: pytest.FixtureRequest) -> None:
        document: Element = request.getfixturevalue(which)
        names = [one.attributes["id"] for one in document.all() if "id" in one.attributes]

        assert len(set(names)) == len(names)
        assert {one.attributes["href"].removeprefix("#") for one in document.all("a")} <= set(names)


def test_who_complies_goes_before_what_it_costs(alone: Element) -> None:
    told = [text for level, text in headings(alone) if level == 2]

    assert told.index("Quién cumple") < told.index("Cuánto cuesta") < told.index("Una semana de ejemplo")
    assert [row[:3] for row in rows(table_of(alone, "Quién cumple"))] == [
        [f"{PLAN} *", "✓ sí", "0,00"],
        ["agent", "✓ sí", "0,00"],
        [REFERENCE, "✓ sí", "0,00"],
        ["greedy", "✗ no", "1,50"],
    ]


def test_every_seed_has_its_point(alone: Element) -> None:
    chart = next(one for one in alone.all("svg") if "Ahorro" in one.attributes.get("aria-label", ""))

    assert len(chart.by_class("seed")) == 10  # those of the agent; nobody trains the others
    assert len(chart.by_class("mean")) == 4


def test_the_chart_says_the_same_as_its_table(alone: Element) -> None:
    table = table_of(alone, "Ahorro")
    chart = next(one for one in alone.all("svg") if "Ahorro" in one.attributes.get("aria-label", ""))

    names = [cell.text() for cell in table.one("thead").all("th")]
    told = {row[0]: dict(zip(names, row, strict=True)) for row in rows(table)}
    assert (told[REFERENCE]["Desde"], told[REFERENCE]["Hasta"]) == ("—", "—")  # nobody saves against itself
    assert told["agent"]["Veredicto"] == "gana"
    assert told["greedy"]["Veredicto"] == "pierde"  # it is cheaper, but it does not comply
    words = chart.text()
    for name, row in told.items():
        assert name in words
        assert row["Ahorro"] in words
        assert row["Ahorro"] in chart.attributes["aria-label"]
    assert "no cumple" in words


def test_the_first_sentence_says_who_is_the_best_and_whether_it_wins(several: Element) -> None:
    usual, dear, crowd = (one.text() for one in several.by_class("lead"))

    assert f"El mejor de los que compiten con {REFERENCE} es agent, y gana: su ahorro por vivienda y semana es de " in usual
    assert f"es agent, y pierde: su ahorro por vivienda y semana es de {MINUS}" in dear
    assert f"De los que compiten con {REFERENCE} no cumple ninguno" in crowd


def test_who_has_seen_the_future_is_nobodys_rival(alone: Element, tmp_path: Path) -> None:
    lead = alone.by_class("lead")[0]
    assert lead.one("strong").text() == "agent"  # and not the plan, which is cheaper
    assert "* Conoce el futuro" in alone.text()

    nobody = read(page("Nobody", [read_run(write_run(tmp_path / "run", bounds=[PLAN, "agent"]))]))
    assert "no cumple ninguno" in nobody.by_class("lead")[0].text()


def test_the_front_is_told_by_how_many_are_in_it(tmp_path: Path) -> None:
    def told(metric: str, value: float, *methods: str) -> str:
        those = (pl.col("metric") == metric) & pl.col("method").is_in(methods)
        changed = scores(1).with_columns(value=pl.when(those).then(value).otherwise("value"))
        document = read(page("Front", [read_run(write_run(tmp_path / "run", rows=changed, bounds=[PLAN, "greedy"]))]))
        (figure,) = [one for one in document.all("figure") if "Coste y pico" in one.text()]
        return figure.one("figcaption").text()

    assert "Nadie de los que compiten y cumplen mejora a B en ninguna de las dos cosas" in told("community_peak_kw", 1.0, "agent")
    assert "La línea une a los que están en el frente" in told("community_peak_kw", 30.0, "agent")
    assert "no cumple ninguno" in told("excess_kwh", 0.1, "agent", REFERENCE)


def test_each_letter_goes_beside_its_point_and_towards_the_middle(alone: Element) -> None:
    """Above it, a letter would cover the seeds that only change the cost, and at the end of the chart it would go out."""
    chart = next(one for one in alone.all("svg") if one.attributes.get("aria-label", "").startswith("Pico de la comunidad"))
    letters = {one.text(): one.attributes for one in chart.by_class("name")}

    assert sorted(letters) == ["A", "B", "C", "D"]
    sides = [(float(one["x"].removesuffix("%")) > 50, float(one["dx"]) < 0, one["text-anchor"]) for one in letters.values()]
    assert set(sides) == {(True, True, "end"), (False, False, "start")}


def test_the_front_leaves_out_who_does_not_comply_and_who_has_seen_the_future(alone: Element) -> None:
    table = table_of(alone, "Coste y pico")

    names = [cell.text() for cell in table.one("thead").all("th")]
    ahead = {row[1]: row[names.index("En el frente")] for row in rows(table)}
    assert ahead == {f"{PLAN} *": "cota", "agent": "sí", REFERENCE: "no", "greedy": "no"}


def test_the_week_is_told_row_by_row(alone: Element, tmp_path: Path) -> None:
    week = read_run(write_run(tmp_path / "again")).week

    shown = [one for one in alone.all("table") if "hora a hora" in one.one("caption").text()]

    assert [REFERENCE in one.one("caption").text() for one in shown] == [True, False, False]  # the reference goes first
    for table, method in zip(shown, (REFERENCE, "agent", PLAN), strict=True):
        assert method in table.one("caption").text()
        names = [cell.text() for cell in table.one("thead").all("th")]
        cells = rows(table)
        mine = week.filter(method=method)
        assert len(cells) == 168
        for title, column in (
            ("Contador, kW", "net_kw"),
            ("Batería, kWh", "battery_kwh"),
            ("Pico hasta entonces, kW", "peak_kw"),
        ):
            assert [row[names.index(title)] for row in cells] == [number(value, 2) for value in mine[column]]
        assert cells[18][names.index("Hora")] == "18:00"


def heights(line: Element) -> list[float]:
    """Those of a line of steps, from its first row. In a drawing, up is less."""
    return [float(height) for height in re.findall(r"(?:M0 |V)([\d.]+)", line.attributes["d"])]


def test_the_weeks_have_the_same_scale(alone: Element) -> None:
    """The cars of these three take 7.4, 6.4 and 4.4 kW. The first one fills its strip and the others only a part."""
    rises: list[float] = []
    for chart in [one for one in alone.all("svg") if "hora a hora" in one.attributes.get("aria-label", "")]:
        car = [one.text() for one in chart.by_class("name")].index("Coche, kW")
        line = heights(chart.by_class("line")[car])
        rises.append(max(line) - min(line))

    assert [rise / rises[0] for rise in rises] == pytest.approx([1, 6.4 / 7.4, 4.4 / 7.4], abs=0.01)


def test_the_peak_of_the_week_is_a_stair_that_only_goes_up(alone: Element, tmp_path: Path) -> None:
    week = read_run(write_run(tmp_path / "again")).week.filter(method=REFERENCE)
    chart = next(one for one in alone.all("svg") if REFERENCE in one.attributes.get("aria-label", "") and one.by_class("peak"))

    (line,) = chart.by_class("peak")
    stairs = heights(line)
    assert len(stairs) == week["peak_kw"].n_unique()
    assert stairs == sorted(stairs, reverse=True)
    assert len(chart.by_class("point")) == 168  # an answer for whoever points at any hour


def test_what_happens_in_every_condition_goes_in_a_map(several: Element) -> None:
    table = table_of(several, "Mapa")

    names = [cell.text() for cell in table.one("thead").all("th")]
    assert names == ["Control", "Usual weather", "Dear energy", "More cars"]
    agent = next(row for row in rows(table) if row[0] == "agent")
    assert ["gana" in agent[1], "pierde" in agent[2], "no cumple" in agent[3]] == [True, True, True]
    assert re.search(r"\d,\d\d", agent[1])
    assert MINUS in agent[2]
    assert next(row for row in rows(table) if row[0] == REFERENCE)[1:] == ["• referencia"] * 3


def test_a_reference_that_does_not_comply_is_told_in_the_map(tmp_path: Path) -> None:
    failing = scores(2).with_columns(value=pl.when(method=REFERENCE, metric="excess_kwh").then(0.1).otherwise("value"))
    run = read_run(write_run(tmp_path / "run", rows=failing))

    table = table_of(read(page("Twice", [run, run])), "Mapa")

    assert next(row for row in rows(table) if row[0] == REFERENCE)[1:] == ["✗ no cumplereferencia"] * 2  # two lines


def test_what_is_not_in_the_chart_is_not_explained(alone: Element, tmp_path: Path) -> None:
    rules = scores(1).filter(pl.col("method") != "greedy")
    simple = read(page("Rules", [read_run(write_run(tmp_path / "run", rows=rules))]))

    assert [one.text() for one in alone.by_class("key")[0].all("li")][:2] == ["media", "no cumple"]
    assert "cada semilla" in alone.by_class("key")[0].text()
    assert [one.text() for one in simple.by_class("key")[0].all("li")][:2] == ["media", "intervalo del 95\N{NO-BREAK SPACE}%"]
    assert "cada semilla" not in simple.text()
    assert "el de las semillas" in alone.text()
    assert "el de las semillas" not in simple.text()  # nobody trained them


def test_each_condition_has_its_own_part(several: Element) -> None:
    assert [text for level, text in headings(several) if level == 2] == [
        "Mapa de condiciones",
        "Usual weather",
        "Dear energy",
        "More cars",
    ]


def test_a_name_that_somebody_else_wrote_is_only_text(tmp_path: Path) -> None:
    bad = '<img src=x onerror="alert(1)">'
    renamed = scores(2).with_columns(pl.col("method").replace("agent", bad))
    run = write_run(tmp_path / "bad", title="</title><script>", rows=renamed)

    document = read(page("</h1><script>alert(1)</script>", [read_run(run)] * 2))

    assert document.all("script", "img") == []
    assert bad in document.one("body").text()
    assert document.one("h1").text() == "</h1><script>alert(1)</script>"


def test_where_the_numbers_come_from_is_told(alone: Element) -> None:
    facts = {name.text(): fact.text() for name, fact in zip(alone.all("dt"), alone.all("dd"), strict=True)}

    assert (facts["Pronóstico"], facts["Capa de seguridad"]) == ("persistence", "boxes")
    assert facts["Orden"] == "energypilot evaluate --config study.yaml"
    assert facts["Versión del código"] == "0123456789ab"
    assert facts["Fecha"] == "30-12-2026, 12:00 (UTC+01:00)"
    assert facts["Semillas, por su número"] == "0, 1, 2"
    assert "inventadas" in alone.text()  # nobody lives in these homes
    assert "sin confirmar" not in alone.text()


@pytest.mark.parametrize("clean", [False, None])
def test_a_run_that_nobody_can_repeat_says_so_at_the_top(tmp_path: Path, clean: bool | None) -> None:
    run = read_run(write_run(tmp_path / "run", clean=clean))

    alone, twice = (read(page("Draft", runs)).text().partition("Quién cumple")[0] for runs in ([run], [run, run]))

    assert "Esta ejecución tenía cambios sin confirmar en Git" in alone
    assert "Alguna de estas ejecuciones tenía cambios sin confirmar en Git" in twice
    assert "no se pueden publicar" in alone


def test_few_seeds_are_only_a_first_look(tmp_path: Path) -> None:
    few = read(page("Few", [read_run(write_run(tmp_path / "few", rows=scores(3)))]))
    enough = read(page("Enough", [read_run(write_run(tmp_path / "enough"))]))

    assert "exploratorio" in few.text()
    assert "exploratorio" not in enough.text()


def test_a_number_and_its_sign_are_never_in_two_lines(alone: Element) -> None:
    assert "95\N{NO-BREAK SPACE}%" in alone.text()
    assert not re.search(r"\d %", alone.text())


def test_what_does_not_apply_is_a_dash_and_not_a_number(alone: Element) -> None:
    told = {row[0]: row[1:] for row in rows(table_of(alone, "Todos los indicadores"))}

    assert told["Autoconsumo"] == ["—"] * 4
    assert not re.search(r"\bnan\b", alone.text(), re.IGNORECASE)


def test_the_same_runs_give_the_same_page(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run")

    assert page("Same", [read_run(run)]) == page("Same", [read_run(run)])


def test_a_run_that_did_not_finish_has_no_page(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run")
    (run / "status.json").write_text('{"status": "failed", "reason": "OSError: full"}')

    with pytest.raises(ReportError, match=r"status\.json says that the run is failed"):
        read_run(run)


def test_a_run_without_a_comparison_says_what_to_do(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run")
    (run / "comparison.csv").unlink()

    with pytest.raises(ReportError, match=r"comparison\.csv: there is no such file\. Write `compare` in the configuration"):
        read_run(run)
