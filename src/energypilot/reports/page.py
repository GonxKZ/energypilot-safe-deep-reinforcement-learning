"""A page with the results of some runs, in one file that asks nobody for anything: no script, no font and no network.

It tells first who complies and then what each control costs, because a cheap control that misses its service is no use.
"""

import re
from collections.abc import Sequence
from datetime import datetime
from itertools import pairwise
from math import isnan
from pathlib import Path
from string import ascii_uppercase
from typing import Any

import numpy as np
import polars as pl

from energypilot.contracts.arrays import Bools, Floats
from energypilot.reports._html import Markup, tag
from energypilot.reports._words import column, is_number, number, told
from energypilot.reports.charts import SIGNS, Panel, Place, Saving, plane, savings, week
from energypilot.reports.run import Played
from energypilot.statistics.compare import SEEDS_FOR_IQM, UNITS_TO_TRUST
from energypilot.statistics.pareto import front
from energypilot.statistics.robustness import robustness
from energypilot.statistics.summary import LABELS

DAYS = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
STRIPS = {
    "buy": "Precio de compra",
    "load_kw": "Demanda, kW",
    "pv_kw": "Sol, kW",
    "battery_kwh": "Batería, kWh",
    "car_kw": "Coche, kW",
    "appliance_kw": "Aparatos, kW",
    "net_kw": "Contador, kW",
}
PEAK = "Pico hasta entonces, kW"
OUT = "no cumple"
MAP = "Mapa de condiciones"
STAR = "* Conoce el futuro: dice cuánto se podría ahorrar, pero no compite con los demás."


def page(title: str, runs: Sequence[Played]) -> str:
    """The whole document. With several runs, each one is a condition, and a map tells what happens in all of them."""
    style = Path(__file__).with_name("page.css").read_text(encoding="utf-8")
    if len(runs) == 1:
        body = [_headline(runs[0]), *_notices(runs), *_run(runs[0], "h2", "")]
    else:
        places = {"mapa": MAP, **{f"condicion-{i}": run.title for i, run in enumerate(runs, 1)}}
        links = [tag("li", tag("a", name, href=f"#{place}")) for place, name in places.items()]
        body = [*_notices(runs), tag("nav", tag("ul", *links), aria_label="Partes de la página"), _map(runs)]
        for i, run in enumerate(runs, 1):
            heading = tag("h2", run.title, id=f"condicion-{i}")
            body.append(tag("section", heading, _headline(run), *_run(run, "h3", f" (condición {i}: {run.title})")))
    head = [
        Markup('<meta charset="utf-8">'),
        Markup('<meta name="viewport" content="width=device-width, initial-scale=1">'),
        Markup('<meta name="color-scheme" content="light dark">'),
        tag("title", title),
        tag("style", Markup(style)),
    ]
    whole = tag("html", tag("head", *head), tag("body", tag("main", tag("h1", title), *body)), lang="es")
    return "<!DOCTYPE html>\n" + re.sub(r"(?<=\d) %", "\N{NO-BREAK SPACE}%", whole) + "\n"  # never in two lines


def _headline(run: Played) -> Markup:
    """The answer, before any table."""
    said = [f"Cumplen {run.comparison['complies'].sum()} de {run.comparison.height} controles. "]
    if best := run.best:
        ruled = {"unknown": "no se sabe si gana"}.get(best["verdict"], told("verdict", best["verdict"]))
        said += [f"El mejor de los que compiten con {run.reference} es ", tag("strong", best["method"]), f", y {ruled}: "]
        said.append(f"su ahorro por vivienda y semana es de {told('gain', best['gain'])}")
        said.append("." if isnan(best["low"]) else f", {_interval(best)} con un 95 % de confianza.")
    else:
        said.append(f"De los que compiten con {run.reference} no cumple ninguno.")
    return tag("p", *said, class_="lead")


def _called(row: dict[str, Any]) -> str:
    return f"{row['method']} *" if row["bound"] else row["method"]


def _notices(runs: Sequence[Played]) -> list[Markup]:
    """What has to be known before reading a number."""
    notes: list[str] = []
    if any(run.manifest["clean"] is not True for run in runs):
        which = "Esta ejecución" if len(runs) == 1 else "Alguna de estas ejecuciones"
        notes.append(
            f"{which} tenía cambios sin confirmar en Git o no dice de qué versión del código sale: sus números no se pueden "
            "publicar."
        )
    if any(bank["split"] == "synthetic" for run in runs for bank in run.manifest["banks"]):
        notes.append(
            "Las viviendas son inventadas: estos números enseñan cómo se comparan los controles, no lo que ahorra una casa."
        )
    return [tag("p", one, class_="notice") for one in notes]


def _run(run: Played, heading: str, where: str) -> list[Markup]:
    """Everything about a run. ``where`` tells its tables from those of the others."""
    parts = [
        ("Quién cumple", _compliance(run, where)),
        ("Cuánto cuesta", _cost(run, where)),
        ("Coste y pico", _front(run, where, ("community_peak_kw", "Pico de la comunidad, kW"), keep=True)),
    ]
    if _means(run, "service_kwh").max() > 0:
        parts.append(("Coste y servicio", _front(run, where, ("service_kwh", "Servicio sin dar, kWh"), keep=False)))
    parts += [("Una semana de ejemplo", _week(run, where)), ("De dónde salen los números", _origin(run, where))]
    return [tag("section", tag(heading, title), *pieces) for title, pieces in parts]


def _compliance(run: Played, where: str) -> list[Markup]:
    names = ("service_kwh", "excess_kwh", "request_kwh")
    rows = [
        [
            _called(row),
            "✓ sí" if row["complies"] else "✗ no",
            *(told(name, row[name]) for name in names),
            f"{row['complying']} de {row['seeds']}",
        ]
        for row in run.comparison.to_dicts()
    ]
    header = ["Control", "Cumple", *(column(name).title for name in names), "Semillas que cumplen"]
    return [
        tag(
            "p",
            f"Cumple quien no deja sin dar más de {number(run.service_kwh, 2)} kWh de servicio por vivienda y semana y no causa "
            "ningún exceso evitable sobre los límites de potencia. Quien no cumple va detrás de quien cumple, cueste lo que "
            "cueste. Lo pedido de más se publica, pero no descalifica: mide cuánto se apoya un control en el filtro.",
        ),
        _table(f"Quién cumple, por vivienda y semana{where}", header, rows),
        *([tag("p", STAR)] if run.comparison["bound"].any() else []),
    ]


def _cost(run: Played, where: str) -> list[Markup]:
    costs = run.indicators.select(*LABELS, value="cost")
    of_seeds = robustness(costs, reference=run.reference)
    rivals = pl.col("method") != run.reference  # nobody saves against itself
    rows = run.comparison.with_columns(pl.when(rivals).then(pl.col("low", "high")).otherwise(np.nan)).to_dicts()
    drawn = [
        Saving(
            name=_called(row),
            gain=row["gain"],
            low=row["low"],
            high=row["high"],
            verdict=told("verdict", row["verdict"]) if row["complies"] else OUT,
            seeds=tuple(of_seeds.filter(method=row["method"])["gain"]),
        )
        for row in rows
    ]
    what = f"Ahorro por vivienda y semana frente a {run.reference}"
    words = "; ".join(f"{one.name}: {told('gain', row['gain'])}, {one.verdict}" for row, one in zip(rows, drawn, strict=True))
    names = ["verdict", "cost", "gain", "low", "high", "worst", "worst_fifth", "won", "failures", "seeds"]
    names += ["position"] if run.plan else []
    cells = [[_called(row), *(told(name, row[name]) for name in names)] for row in rows]
    return [
        tag(
            "figure",
            tag("figcaption", f"{what}, en la moneda de la tarifa. A la derecha del cero se paga menos."),
            _legend(drawn),
            savings(drawn, margin=run.margin, label=f"{what}. {words}."),
            _folded(
                "Los mismos datos en una tabla",
                _table(f"{what}{where}", ["Control", *(column(name).title for name in names)], cells),
            ),
        ),
        *(tag("p", note) for note in _cautions(run)),
    ]


def _legend(drawn: Sequence[Saving]) -> Markup:
    """What each mark is, without those that this chart does not have."""
    marks = {
        "media": tag("circle", class_="mean", cx=14, cy=7, r=5.5),
        "no cumple": tag("circle", class_="mean out", cx=14, cy=7, r=5.5),
        "intervalo del 95 %": tag("line", class_="interval", x1=3, x2=25, y1=7, y2=7),
        "cada semilla": tag("circle", class_="seed", cx=14, cy=7, r=4),
        "±2 % del coste de la referencia: no importa": tag("rect", class_="band", x=2, y=0, width=24, height=14),
    }
    if all(one.verdict != OUT for one in drawn):
        del marks["no cumple"]
    if all(len(one.seeds) == 1 for one in drawn):
        del marks["cada semilla"]
    keys = [tag("li", tag("svg", mark, viewBox="0 0 28 14", aria_hidden="true"), words) for words, mark in marks.items()]
    return tag("ul", *keys, class_="key")


def _cautions(run: Played) -> list[str]:
    """How the intervals are made and when they are worth less than they seem."""
    first = run.comparison.row(0, named=True)
    drawn = "tramos de tiempo" if first["unit"] == "block" else "comunidades"
    notes = [f"El intervalo sale de volver a sortear {drawn}: dice si el resultado aguanta en otras condiciones."]
    if (run.comparison["seeds"] > 1).any():
        notes = [
            f"El intervalo es el más ancho de dos: el de las semillas y el que vuelve a sortear a la vez semillas y {drawn}. "
            "El primero dice si el método es estable; el segundo, si el resultado aguanta en otras condiciones."
        ]
    if first["units"] < UNITS_TO_TRUST:
        notes.append(f"Hay menos de {UNITS_TO_TRUST} {drawn} para sortear, así que los intervalos son solo orientativos.")
    few = run.comparison.filter(pl.col("seeds").is_between(2, SEEDS_FOR_IQM - 1))["method"].to_list()
    if few:
        notes.append(f"Con menos de {SEEDS_FOR_IQM} semillas, esto es exploratorio: {', '.join(few)}.")
    if run.plan:
        notes.append(
            f"J es la parte de lo que ahorra {run.plan}, el mejor plan conocido, que consigue cada uno: 0 es {run.reference} y 1 "
            "es ese plan. Si el plan no ahorra al menos un 5 %, no hay margen que repartir y no se calcula."
        )
    return notes


def _front(run: Played, where: str, other: tuple[str, str], *, keep: bool) -> list[Markup]:
    """Cost against something else that has to be low. With ``keep``, who does not comply cannot be in the front."""
    name, title = other
    rows = run.comparison.to_dicts()
    points = np.stack([_means(run, name), _means(run, "cost")], 1)
    plays: Bools = np.array([not row["bound"] and (row["complies"] or not keep) for row in rows], np.bool_)
    ahead = plays.copy()
    ahead[plays] = front(points[plays])
    seeds = run.indicators.group_by("method", "seed", maintain_order=True).agg(pl.col(name, "cost").mean())
    places = [
        Place(
            letter=ascii_uppercase[i] if i < len(ascii_uppercase) else str(i + 1),
            name=_called(row),
            x=float(points[i, 0]),
            y=float(points[i, 1]),
            ahead=bool(ahead[i]),
            out=not row["complies"],
            seeds=tuple(seeds.filter(method=row["method"]).select(name, "cost").iter_rows()),
        )
        for i, row in enumerate(rows)
    ]
    cells = [
        [
            *(one.letter, one.name, number(one.x, 2), number(one.y, 2)),
            "cota" if row["bound"] else "sí" if one.ahead else "no",
            "no" if one.out else "sí",
        ]
        for row, one in zip(rows, places, strict=True)
    ]
    words = "; ".join(f"{one.letter}, {one.name}: {number(one.x, 2)} y {number(one.y, 2)}" for one in places)
    best = [one.letter for one in places if one.ahead]
    label = f"{title} y coste de cada control. {words}. En el frente: {', '.join(best) or 'nadie'}."
    what, who = ("Coste y pico", "compiten y cumplen") if keep else ("Coste y servicio", "compiten")
    return [
        tag(
            "figure",
            tag("figcaption", f"Abajo y a la izquierda es mejor. {_ahead(best, who)}"),
            plane(places, titles=(title, "Coste"), label=label),
            _table(f"{what}{where}", ["Letra", "Control", title, "Coste", "En el frente", "Cumple"], cells, head=1),
        )
    ]


def _ahead(best: Sequence[str], who: str) -> str:
    """What the front says. With a single one in it there is no line to see."""
    if not best:
        return "De los que compiten no cumple ninguno, así que no hay frente."
    if len(best) == 1:
        return f"Nadie de los que {who} mejora a {best[0]} en ninguna de las dos cosas."
    return f"La línea une a los que están en el frente: de los que {who}, ninguno es mejor que ellos en las dos cosas."


def _means(run: Played, name: str) -> Floats:
    """Mean of an indicator, one for each method in the order of the comparison."""
    return run.comparison[name].to_numpy().astype(np.float64)


def _week(run: Played, where: str) -> list[Markup]:
    best = run.best
    shown = dict.fromkeys(name for name in (run.reference, best["method"] if best else None, run.plan) if name)
    rows = run.week.filter(pl.col("method").is_in(list(shown)))
    strips = {name: title for name, title in STRIPS.items() if name in rows.columns and _ends(rows, name) != (0.0, 0.0)}
    first = rows.row(0, named=True)
    return [
        tag(
            "p",
            f"La vivienda {first['home']} en el escenario {first['scenario']}, con la referencia, el mejor de los que cumplen "
            "y el mejor plan conocido, si los hay. El precio, la demanda y el sol son los mismos para todos, y cada franja tiene "
            "la misma escala en todos. La línea de rayas es el pico alcanzado hasta entonces. Al señalar una hora se ven sus "
            "números. Las semanas de los demás están en week.csv.",
        ),
        tag("div", *(_one_week(rows, strips, name, where) for name in shown), class_="weeks"),
    ]


def _one_week(rows: pl.DataFrame, strips: dict[str, str], method: str, where: str) -> Markup:
    mine = rows.filter(method=method)
    minutes = [round(60 * hour) for hour in mine["hour_of_day"]]
    hours = [f"{one // 60:02d}:{one % 60:02d}" for one in minutes]
    of_day: list[int] = mine["day_of_week"].to_list()
    begins = [0, *(i for i in range(1, mine.height) if of_day[i] != of_day[i - 1]), mine.height]
    days = [(DAYS[of_day[a]][:3], a / mine.height, b / mine.height) for a, b in pairwise(begins)]
    names = {**strips, "peak_kw": PEAK}
    cells = [
        [DAYS[day], hour, *(number(value, 2) for value in row)]
        for day, hour, row in zip(of_day, hours, mine.select(list(names)).iter_rows(), strict=True)
    ]
    said = [f"{day} {hour}. " + "; ".join(map(": ".join, zip(names.values(), row, strict=True))) for day, hour, *row in cells]
    emptiest, fullest = (number(end, 2) for end in _ends(mine, "battery_kwh"))
    label = (
        f"Semana de {method}, hora a hora: {', '.join(strips.values())}. "
        f"Su pico es de {number(mine['peak_kw'][-1], 2)} kW y su batería va de {emptiest} a {fullest} kWh."
    )
    table = _table(f"Semana de {method}, hora a hora{where}", ["Día", "Hora", *names.values()], cells, head=1)
    return tag(
        "figure",
        tag("figcaption", tag("strong", method)),
        week([_panel(rows, mine, name, title) for name, title in strips.items()], days=days, said=said, label=label),
        _folded("Hora a hora, en una tabla", table),
    )


def _panel(rows: pl.DataFrame, mine: pl.DataFrame, name: str, title: str) -> Panel:
    """Something of a control, with the scale of all of them, so that two weeks can be compared at a glance."""
    low, high = _ends(rows, name)
    values, low = mine[name].to_numpy(), min(low, 0.0)
    if name == "net_kw":
        return Panel(title, values, low, max(high, _ends(rows, "peak_kw")[1]), mine["peak_kw"].to_numpy())
    return Panel(title, values, low, high)


def _ends(rows: pl.DataFrame, name: str) -> tuple[float, float]:
    values = rows[name].to_numpy()
    return float(values.min()), float(values.max())


def _origin(run: Played, where: str) -> list[Markup]:
    manifest = run.manifest
    bank = manifest["banks"][0]
    commit = manifest["commit"] or "no se sabe"
    facts = {
        "Pronóstico": run.config["forecaster"]["name"],
        "Capa de seguridad": run.config["safety"]["name"],
        "Orden": tag("code", manifest["command"]),
        "Versión del código": tag("code", commit[:12]),
        "Fecha": f"{datetime.fromisoformat(manifest['started']):%d-%m-%Y, %H:%M (%Z)}",
        "Datos": f"{bank['name']}, partición {bank['split']}, huella {bank['fingerprint'][:12]}",
        "Semillas, por su número": ", ".join(str(seed) for seed in manifest["seeds"]),
        "Máquina": f"{manifest['processor']}, {manifest['cores']} núcleos",
        "Duración": f"{number(manifest['duration_s'], 0)} s",
    }
    told_by = [piece for name, fact in facts.items() for piece in (tag("dt", name), tag("dd", fact))]
    names = [name for name in run.indicators.columns if name not in LABELS]
    methods = [_called(row) for row in run.comparison.to_dicts()]
    cells = [[column(name).title, *(told(name, value) for value in run.comparison[name])] for name in names]
    table = _table(f"Todos los indicadores, media por vivienda y semana{where}", ["Indicador", *methods], cells)
    return [tag("dl", *told_by), _folded("Todos los indicadores", table)]


def _map(runs: Sequence[Played]) -> Markup:
    """Controls against conditions: who complies, the verdict and what it saves."""
    found = [{_called(row): row for row in run.comparison.to_dicts()} for run in runs]
    methods = dict.fromkeys(method for of_run in found for method in of_run)
    rows = [[method, *(_judged(of_run.get(method)) for of_run in found)] for method in methods]
    return tag(
        "section",
        tag("h2", MAP, id="mapa"),
        tag(
            "p",
            "Cada casilla dice el veredicto, lo que ahorra por vivienda y semana frente a la referencia de esa condición y su "
            "intervalo del 95 %. Quien no cumple pierde, cueste lo que cueste.",
        ),
        _table("Mapa de controles y condiciones", ["Control", *(run.title for run in runs)], rows),
    )


def _judged(row: dict[str, Any] | None) -> str:
    if row is None:
        return "no juega"
    ruled = told("verdict", row["verdict"])
    shown = ruled if row["complies"] else OUT
    lines = [f"{SIGNS[shown]} {shown}"]
    if row["verdict"] != "reference":
        lines += [told("gain", row["gain"]), _interval(row)]
    elif not row["complies"]:
        lines.append(ruled)
    shade = {"gana": "wins", "pierde": "loses", OUT: "loses"}.get(shown, "even")
    return tag("td", *(tag("span", line, class_="cell") for line in lines), class_=shade)


def _interval(row: dict[str, Any]) -> str:
    """There is none for a control that nobody trains and that played a single stretch of time."""
    return "sin intervalo" if isnan(row["low"]) else f"entre {told('low', row['low'])} y {told('high', row['high'])}"


def _folded(title: str, inside: Markup) -> Markup:
    return tag("details", tag("summary", title), inside)


def _table(caption: str, header: Sequence[str], rows: Sequence[Sequence[str]], *, head: int = 0) -> Markup:
    """A table that scrolls by itself where it does not fit. The column ``head`` names each row."""

    def cell(i: int, words: str) -> Markup:
        if isinstance(words, Markup):
            return words
        if i == head:
            return tag("th", words, scope="row")
        return tag("td", words, class_="number" if is_number(words) else None)

    top = [
        tag("th", name, scope="col", class_="number" if i != head and _numbers(rows, i) else None)
        for i, name in enumerate(header)
    ]
    body = [tag("tr", *(cell(i, words) for i, words in enumerate(row))) for row in rows]
    whole = tag("table", tag("caption", caption), tag("thead", tag("tr", *top)), tag("tbody", *body))
    return tag("div", whole, class_="wide", role="region", aria_label=caption, tabindex=0)


def _numbers(rows: Sequence[Sequence[str]], i: int) -> bool:
    return all(not isinstance(row[i], Markup) and is_number(row[i]) for row in rows)
