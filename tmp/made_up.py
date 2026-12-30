"""Runs with networks, a plan and somebody who does not comply: what the examples do not have. Their numbers are made up."""

import sys
from pathlib import Path

import polars as pl

from tests.reports.results import scores, write_run

folder = Path(sys.argv[1])
agent = pl.col("method") == "agent"
dearer = scores().with_columns(value=pl.when(agent & (pl.col("metric") == "cost")).then(pl.col("value") + 5).otherwise("value"))
higher = scores().with_columns(value=pl.when(agent & (pl.col("metric") == "community_peak_kw")).then(25.0).otherwise("value"))
write_run(folder / "1", title="El tiempo de siempre", rows=higher)
write_run(folder / "2", title="La energía más cara", rows=dearer)
write_run(folder / "3", title="Más coches", rows=scores().with_columns(value=pl.when(agent & (pl.col("metric") == "excess_kwh")).then(0.1).otherwise("value")))
write_run(folder / "4", title="Tres semillas", rows=scores(3))
