"""Every time that somebody plugged a car in twelve residential sites of Norway, and how big those cars probably are."""

from energypilot.registry import Component, Settings
from energypilot.sources.base import Download, Source, SourceFile

_ADDRESS = "https://zenodo.org/api/records/13896176/files"

SOURCE = Download(
    name="norway-sessions",
    files=(
        SourceFile(
            path="Dataset1_charging_reports.csv",
            url=f"{_ADDRESS}/Dataset1_charging_reports.csv/content",
            size=3_105_240,
            sha256="48c15189e2c1acca7a34d4e3789b1d615ddd091849a9803ae39aee8aec474ed2",
        ),
        SourceFile(
            path="Dataset2_user_predictions.csv",
            url=f"{_ADDRESS}/Dataset2_user_predictions.csv/content",
            size=9_687,
            sha256="7596a444545b9d975821f2c61b0bf061a6d3610a1dff0f18dd5e3dc666c372fa",
        ),
    ),
    license="CC BY 4.0 (https://zenodo.org/records/13896176)",
    citation="Sørensen, Å. L. (2024): Data files: Electric vehicle charging dataset with 35,000 charging sessions from 12 "
    "residential locations in Norway. Zenodo. https://doi.org/10.5281/zenodo.13896176",
)
COMPONENT = Component("norway-sessions", Settings, lambda _: SOURCE)
_contract: Source = SOURCE
