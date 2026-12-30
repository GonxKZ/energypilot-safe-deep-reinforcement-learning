"""How much simulated time an agent needs to be better than the rule."""

from collections.abc import Mapping
from typing import Literal

import polars as pl

HOURS_OF_A_YEAR = 8760
STAYS = 4  # evaluations after the first one that also have to be better


def sample_efficiency(
    curves: pl.DataFrame,
    *,
    rule: float,
    step_hours: float,
    tuning_steps: Mapping[str, int] | None = None,
    better: Literal["lower", "higher"] = "lower",
) -> pl.DataFrame:
    """First step in which the median of the seeds beats the rule and goes on doing it for four more evaluations.

    ``curves`` has a row for each method, seed and step, with its value. ``all_steps`` and ``all_years`` also count what
    was spent on choosing the settings of the method. It is null if it never gets there.
    """
    rows: list[dict[str, str | int | float | None]] = []
    for (method,), curve in curves.group_by("method", maintain_order=True):
        medians = curve.group_by("step").agg(pl.col("value").median()).sort("step")
        ahead = (medians["value"] < rule if better == "lower" else medians["value"] > rule).to_list()
        begins = (i for i in range(len(ahead) - STAYS) if all(ahead[i : i + STAYS + 1]))
        first = next(begins, None)
        steps = None if first is None else int(medians["step"][first])
        everything = None if steps is None else steps + (tuning_steps or {}).get(str(method), 0)
        rows.append(
            {
                "method": str(method),
                "steps": steps,
                "years": None if steps is None else steps * step_hours / HOURS_OF_A_YEAR,
                "all_steps": everything,
                "all_years": None if everything is None else everything * step_hours / HOURS_OF_A_YEAR,
            }
        )
    counts = {"steps": pl.Int64, "years": pl.Float64, "all_steps": pl.Int64, "all_years": pl.Float64}
    return pl.DataFrame(rows, schema={"method": pl.String} | counts)
