"""Tables of scores written by hand."""

from collections.abc import Mapping, Sequence

import polars as pl


def table(
    values: Mapping[str, Sequence[Sequence[float]]],
    *,
    metric: str = "cost",
    blocks: Sequence[str] | None = None,
    communities: Sequence[str] | None = None,
) -> pl.DataFrame:
    """``{"method": [[one value per scenario], ...one list per seed]}``, in the shape that ``evaluate`` gives."""
    return pl.DataFrame(
        {
            "method": method,
            "seed": seed,
            "scenario": f"s{j}",
            "community": communities[j] if communities else "a",
            "block": blocks[j] if blocks else f"week-{j}",
            "metric": metric,
            "value": float(value),
        }
        for method, seeds in values.items()
        for seed, scenarios in enumerate(seeds)
        for j, value in enumerate(scenarios)
    )
