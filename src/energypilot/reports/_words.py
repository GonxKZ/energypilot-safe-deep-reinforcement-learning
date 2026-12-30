"""How the names and the numbers of the results are written in Spanish."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from math import isnan

MINUS = "\N{MINUS SIGN}"
NOTHING = "\N{EM DASH}"  # where an indicator does not apply
WORDS = {
    "wins": "gana",
    "ties": "empata",
    "loses": "pierde",
    "unknown": "no se sabe",
    "reference": "referencia",
    "true": "sí",
    "false": "no",
}

type Value = str | float | bool | None


@dataclass(frozen=True, slots=True)
class Column:
    title: str
    tell: Callable[[str], str]


def told(name: str, value: Value) -> str:
    """A value of the column ``name``, from a file or already read."""
    if value is None or value == "" or (isinstance(value, float) and isnan(value)) or value == "NaN":
        return NOTHING
    return column(name).tell(str(value).lower() if isinstance(value, bool) else str(value))


def column(name: str) -> Column:
    """What is known of a column. One that nobody has named here keeps its name and its digits."""
    return COLUMNS.get(name) or Column(name, _as_written)


def number(value: float, decimals: int) -> str:
    """1234.5 is 1.234,50 with two decimals."""
    return f"{value:z,.{decimals}f}".translate(str.maketrans({",": ".", ".": ",", "-": MINUS}))


def is_number(cell: str) -> bool:
    """Whether something already written goes at the right of its column: a number, an interval or a dash."""
    return cell == NOTHING or re.fullmatch(rf"\[?[{MINUS}\d][\d.,; %{MINUS}]*\]?", cell) is not None


def _as_written(text: str) -> str:
    return text.replace(".", ",").replace("-", MINUS) if re.fullmatch(r"-?\d+(\.\d+)?", text) else text


def _with(decimals: int) -> Callable[[str], str]:
    return lambda text: number(float(text), decimals)


def _percent(decimals: int) -> Callable[[str], str]:
    return lambda text: f"{number(100 * float(text), decimals)} %"


def _word(text: str) -> str:
    return WORDS.get(text, text)


def _limits(whose: str, when: str) -> dict[str, Column]:
    start = f"{whose}_excess_{when}"
    where = f"{'casa' if whose == 'home' else 'comunidad'}, {'antes' if when == 'before' else 'después'} del filtro"
    return {
        f"{start}_rows": Column(f"Filas con exceso ({where})", _percent(1)),
        f"{start}_kwh": Column(f"Exceso ({where}), kWh", _with(2)),
        f"{start}_max_kw": Column(f"Exceso máximo ({where}), kW", _with(2)),
        f"{start}_weeks": Column(f"Semanas con exceso ({where})", _percent(0)),
    }


COLUMNS: dict[str, Column] = {
    "method": Column("Control", str),
    "other": Column("Otro", str),
    "seed": Column("Semilla", str),
    "scenario": Column("Escenario", str),
    "community": Column("Comunidad", str),
    "block": Column("Tramo", str),
    # The comparison
    "gain": Column("Ahorro", _with(2)),
    "low": Column("Desde", _with(2)),
    "high": Column("Hasta", _with(2)),
    "interval": Column("Intervalo del 95 %", str),
    "verdict": Column("Veredicto", _word),
    "complies": Column("Cumple", _word),
    "complying": Column("Semillas que cumplen", _with(0)),
    "bound": Column("Conoce el futuro", _word),
    "seeds": Column("Semillas", _with(0)),
    "scenarios": Column("Escenarios", _with(0)),
    "sd": Column("Desviación entre semillas", _with(2)),
    "t_low": Column("Desde, por semillas", _with(2)),
    "t_high": Column("Hasta, por semillas", _with(2)),
    "drawn_low": Column("Desde, por tramos", _with(2)),
    "drawn_high": Column("Hasta, por tramos", _with(2)),
    "iqm": Column("Media intercuartílica", _with(2)),
    "iqm_low": Column("Media intercuartílica, desde", _with(2)),
    "iqm_high": Column("Media intercuartílica, hasta", _with(2)),
    "worst": Column("Peor semilla", _with(2)),
    "failures": Column("Fracasos", _with(0)),
    "failures_low": Column("Fracasos, desde", _percent(0)),
    "failures_high": Column("Fracasos, hasta", _percent(0)),
    "position": Column("J", _with(2)),
    "worst_fifth": Column("Ahorro en el peor 20 %", _with(2)),
    "won": Column("Escenarios que gana", _percent(0)),
    "units": Column("Tramos o comunidades", _with(0)),
    # The indicators, in the order of docs/metricas.md
    "return": Column("Recompensa", _with(2)),
    "cost": Column("Coste", _with(2)),
    "energy_cost": Column("Energía", _with(2)),
    "peak_cost": Column("Término de potencia", _with(2)),
    "wear_cost": Column("Desgaste cobrado", _with(2)),
    "home_peak_kw": Column("Pico de una casa, kW", _with(2)),
    "community_peak_kw": Column("Pico de la comunidad, kW", _with(2)),
    "community_daily_peak_kw": Column("Pico diario medio, kW", _with(2)),
    "community_p99_kw": Column("Percentil 99, kW", _with(2)),
    "self_consumption": Column("Autoconsumo", _percent(1)),
    "self_sufficiency": Column("Autosuficiencia", _percent(1)),
    "co2_kg": Column("CO₂, kg", _with(2)),
    "battery_cycles": Column("Ciclos de batería", _with(2)),
    "battery_life": Column("Vida gastada de la batería", _percent(3)),
    "battery_life_cost": Column("Coste de la vida gastada", _with(2)),
    "service_kwh": Column("Servicio sin dar, kWh", _with(2)),
    "departures_met": Column("Salidas con lo pedido", _percent(1)),
    "served": Column("Parte servida", _percent(1)),
    "impossible_kwh": Column("Imposible de dar, kWh", _with(2)),
    "request_kwh": Column("Pedido de más, kWh", _with(2)),
    "excess_kwh": Column("Exceso evitable, kWh", _with(2)),
    **_limits("home", "before"),
    **_limits("home", "after"),
    **_limits("community", "before"),
    **_limits("community", "after"),
    "filter_share": Column("Horas en que actúa el filtro", _percent(1)),
    "fallback_share": Column("Horas en que manda la reserva", _percent(1)),
    "filter_distance_kw": Column("Lo que corrige el filtro, kW", _with(3)),
    "alarms": Column("Alarmas por semana", _with(1)),
    "decision_ms": Column("Decisión, ms por casa", _with(3)),
    "decision_ms_p95": Column("Decisión, percentil 95, ms por casa", _with(3)),
}
