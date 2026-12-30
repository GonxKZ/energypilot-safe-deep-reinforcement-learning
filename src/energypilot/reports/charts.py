"""The charts of the page, written here as SVG and without a library.

Horizontal places are percentages, so a chart takes the width that there is and its letters keep their size. Nothing is
told by a colour alone, and every mark tells its numbers to whoever points at it.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, floor, isfinite, log10
from textwrap import wrap

import numpy as np

from energypilot.contracts.arrays import Floats
from energypilot.reports._html import Markup, tag
from energypilot.reports._words import number

LINE = 19  # px from a line of text to the next one
SIGNS = {"gana": "▲", "pierde": "▼", "empata": "=", "no se sabe": "?", "no cumple": "✗", "referencia": "•"}


@dataclass(frozen=True, slots=True)
class Axis:
    """Round numbers from one side of the chart to the other."""

    ticks: tuple[float, ...]
    decimals: int
    left: int  # % of the width that goes before the first tick

    @classmethod
    def around(cls, values: Iterable[float], *, left: int = 5) -> "Axis":
        there = [value for value in values if isfinite(value)]
        low, high = min(there), max(there)
        width = high - low or abs(high) or 1.0
        power = 10.0 ** floor(log10(width / 4))
        step = next(n * power for n in (1, 2, 5, 10) if n * power >= width / 4)
        first = floor(low / step)
        last = max(ceil(high / step), first + 1)
        return cls(tuple(i * step for i in range(first, last + 1)), max(0, -floor(log10(step))), left)

    def part(self, value: float) -> float:
        """How far it is, from 0 to 1."""
        return (value - self.ticks[0]) / (self.ticks[-1] - self.ticks[0])

    def place(self, value: float) -> float:
        """The same in % of the width, with room at both sides for the letters of the first and the last tick."""
        return self.left + (95 - self.left) * self.part(value)

    def across(self, value: float) -> str:
        return f"{self.place(value):.2f}%"


@dataclass(frozen=True, slots=True)
class Saving:
    """What a method saves."""

    name: str
    gain: float
    low: float
    high: float
    verdict: str  # one of ``SIGNS``
    seeds: tuple[float, ...]


def savings(told: Sequence[Saving], *, margin: float, label: str) -> Markup:
    """A row for each method: its mean, its interval and, below, a point for each seed."""
    x = Axis.around([0.0, -margin, margin, *(end for one in told for end in (one.gain, one.low, one.high, *one.seeds))])
    rows: list[Markup] = []
    top = 4
    for one in told:
        row, height = _saving(one, x, top)
        rows.append(row)
        top += height
    width = f"{x.place(margin) - x.place(-margin):.2f}%"
    band = tag("rect", class_="band", x=x.across(-margin), y=0, width=width, height=top)
    zero = tag("line", class_="zero", x1=x.across(0), x2=x.across(0), y1=0, y2=top)
    return _chart(label, top + 26, band, *_uprights(x, top), zero, *rows)


def _saving(one: Saving, x: Axis, top: int) -> tuple[Markup, int]:
    lines, many = wrap(one.name, 25), len(one.seeds) > 1
    track, height = top + LINE * len(lines) + 9, LINE * len(lines) + (42 if many else 30)
    said, interval = number(one.gain, 2), ""
    marks = [_text(line, 0, top + 14 + LINE * i, class_="name") for i, line in enumerate(lines)]
    marks.append(_text(f"{said} {SIGNS[one.verdict]} {one.verdict}", "100%", top + 14, text_anchor="end"))
    if isfinite(one.low):
        interval = f", de {number(one.low, 2)} a {number(one.high, 2)}"
        marks.append(tag("line", class_="interval", x1=x.across(one.low), x2=x.across(one.high), y1=track, y2=track))
    if many:
        marks += [tag("circle", class_="seed", cx=x.across(seed), cy=track + 13, r=4) for seed in one.seeds]
    marks.append(tag("circle", class_=_mean(out=one.verdict == "no cumple"), cx=x.across(one.gain), cy=track, r=5.5))
    whole = tag("rect", class_="point", x=0, y=top, width="100%", height=height)
    return tag("g", tag("title", f"{one.name}: {said}{interval}, {one.verdict}"), whole, *marks), height


@dataclass(frozen=True, slots=True)
class Place:
    """A method between two things that are better when they are low."""

    letter: str
    name: str
    x: float
    y: float
    ahead: bool  # nobody is better in both
    out: bool  # it does not comply
    seeds: tuple[tuple[float, float], ...]


def plane(places: Sequence[Place], *, titles: tuple[str, str], label: str) -> Markup:
    """A point with its letter for each method, the small ones of its seeds and the line that nobody has crossed."""
    dots = [dot for place in places for dot in ((place.x, place.y), *place.seeds)]
    x, y = Axis.around((a for a, _ in dots), left=12), Axis.around(b for _, b in dots)  # the numbers of y go at the left
    top, bottom = 34, 274

    def down(value: float) -> float:
        return bottom - (bottom - top) * y.part(value)

    levels = [tag("line", class_="grid", x1=0, x2="100%", y1=down(tick), y2=down(tick)) for tick in y.ticks]
    heights = [_text(number(tick, y.decimals), 0, down(tick) - 4, class_="quiet") for tick in y.ticks]
    corners = list(pairwise(sorted((place.x, place.y) for place in places if place.ahead)))
    stairs = [tag("line", class_="front", x1=x.across(a), x2=x.across(c), y1=down(b), y2=down(b)) for (a, b), (c, _) in corners]
    stairs += [tag("line", class_="front", x1=x.across(c), x2=x.across(c), y1=down(b), y2=down(d)) for (_, b), (c, d) in corners]
    seeds = [
        tag("circle", class_="seed", cx=x.across(a), cy=down(b), r=3.5)
        for place in places
        for a, b in (place.seeds if len(place.seeds) > 1 else ())
    ]
    means = [
        tag(
            "circle",
            tag("title", f"{one.letter}, {one.name}: {titles[0]} {number(one.x, 2)}; {titles[1]} {number(one.y, 2)}"),
            class_=_mean(out=one.out),
            cx=x.across(one.x),
            cy=down(one.y),
            r=5.5,
        )
        for one in places
    ]
    return _chart(
        label,
        bottom + 44,
        *levels,
        *_uprights(x, bottom),
        *heights,
        *stairs,
        *seeds,
        *means,
        *_letters(places, x, down),
        _text(titles[1], 0, 12, class_="quiet"),
        _text(titles[0], "100%", bottom + 38, class_="quiet", text_anchor="end"),
    )


def _letters(places: Sequence[Place], x: Axis, down: Callable[[float], float]) -> list[Markup]:
    """The letter beside each point, towards the middle. Those that would fall on one another are written together."""
    groups: list[tuple[list[str], float, float]] = []
    for one in places:
        near = (names for names, a, b in groups if abs(x.place(one.x) - a) < 5 and abs(down(one.y) - b) < LINE)
        names = next(near, None)
        if names is None:
            groups.append(([one.letter], x.place(one.x), down(one.y)))
        else:
            names.append(one.letter)
    # Above the point it would cover its seeds when only the cost tells them apart.
    sides = {True: {"dx": -9, "text_anchor": "end"}, False: {"dx": 9, "text_anchor": "start"}}
    return [_text(", ".join(names), f"{a:.2f}%", b - 8, class_="name", **sides[a > 50]) for names, a, b in groups]


@dataclass(frozen=True, slots=True, eq=False)
class Panel:
    """Something that is measured in every row of a week."""

    title: str
    values: Floats
    low: float  # those of every method, so that two charts can be compared
    high: float
    peak: Floats | None = None  # drawn above, as a line of dashes


PANEL, GAP = 46, 26  # px


def week(panels: Sequence[Panel], *, days: Sequence[tuple[str, float, float]], said: Sequence[str], label: str) -> Markup:
    """One strip for each thing, all with the same hours. ``said`` is what each row tells when somebody points at it.

    ``days`` are the names with the part of the width where each one begins and ends.
    """
    bottom = (PANEL + GAP) * len(panels)
    nights = [tag("line", class_="grid", x1=f"{100 * a:.2f}%", x2=f"{100 * a:.2f}%", y1=0, y2=bottom) for _, a, _ in days[1:]]
    names = [_text(name, f"{50 * (a + b):.2f}%", bottom + 14, class_="quiet", text_anchor="middle") for name, a, b in days]
    strips = [piece for i, panel in enumerate(panels) for piece in _strip(panel, (PANEL + GAP) * i)]
    rows = [tag("rect", tag("title", words), class_="point", x=i, y=0, width=1, height=bottom) for i, words in enumerate(said)]
    return _chart(label, bottom + 20, *nights, *strips, *names, _stretched(rows, len(said), 0, bottom))


def _strip(panel: Panel, top: int) -> list[Markup]:
    room = panel.high - panel.low or 1.0

    def down(value: float) -> float:
        return PANEL - 1 - (PANEL - 2) * (value - panel.low) / room

    line = _steps(panel.values, down)
    area = tag("path", class_="area", d=f"{line}V{down(0):.1f}H0Z")
    marks = [area, tag("path", class_="line", d=line)]
    if panel.peak is not None:
        marks.append(tag("path", class_="peak", d=_steps(panel.peak, down)))
    base = top + GAP - 6
    return [
        _text(panel.title, 0, top + 14, class_="name"),
        _text(f"máx. {number(float(panel.values.max()), 2)}", "100%", top + 14, class_="quiet", text_anchor="end"),
        tag("line", class_="axis", x1=0, x2="100%", y1=base + down(0), y2=base + down(0)),
        _stretched(marks, panel.values.size, base, PANEL),
    ]


def _steps(values: Floats, down: Callable[[float], float]) -> str:
    """A line that keeps each value during its whole row."""
    changes = np.flatnonzero(np.diff(values)) + 1
    return f"M0 {down(values[0]):.1f}" + "".join(f"H{i}V{down(values[i]):.1f}" for i in changes) + f"H{values.size}"


def _stretched(marks: Sequence[Markup], rows: int, top: int, height: int) -> Markup:
    """Marks drawn in rows instead of pixels, that take the whole width."""
    box = {"viewBox": f"0 0 {rows} {height}", "preserveAspectRatio": "none", "aria_hidden": "true"}
    return tag("svg", *marks, x=0, y=top, width="100%", height=height, **box)


def _uprights(x: Axis, height: int) -> list[Markup]:
    lines = [tag("line", class_="grid", x1=x.across(tick), x2=x.across(tick), y1=0, y2=height) for tick in x.ticks]
    words = [
        _text(number(tick, x.decimals), x.across(tick), height + 18, class_="quiet", text_anchor="middle") for tick in x.ticks
    ]
    return lines + words


def _mean(*, out: bool) -> str:
    return "mean out" if out else "mean"  # who does not comply is hollow


def _text(words: str, x: float | str, y: float, **more: str | float) -> Markup:
    return tag("text", words, x=x, y=y, **more)


def _chart(label: str, height: float, *children: Markup) -> Markup:
    return tag("svg", *children, class_="chart", width="100%", height=height, role="img", aria_label=label)
