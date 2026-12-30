"""One year of seventeen Californian homes, by hours: demand, sun on their roofs, weather, prices and CO2."""

from energypilot.registry import Component, Settings
from energypilot.sources.base import Download, Source, listed

SOURCE = Download(
    name="citylearn-2022",
    files=listed(
        "citylearn_2022.json",
        # The commit of CityLearn 3.10.3.
        "https://raw.githubusercontent.com/citylearn-project/CityLearn/bbfdea837ee63d15f924c1790f43b1388c0002b2"
        "/data/datasets/citylearn_challenge_2022_phase_all",
    ),
    license="CC0 1.0 (https://api.datacite.org/dois/10.18738/T8/0YLJ6Q)",
    citation="Nweye, K., Siva, S. and Nagy, G. Z. (2023): The CityLearn Challenge 2022, version 1.1. Texas Data Repository. "
    "https://doi.org/10.18738/T8/0YLJ6Q",
)
COMPONENT = Component("citylearn-2022", Settings, lambda _: SOURCE)
_contract: Source = SOURCE
