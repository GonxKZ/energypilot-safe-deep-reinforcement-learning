"""An energy community of thirty Portuguese members, by quarters of an hour, with appliances that can wait."""

from energypilot.registry import Component, Settings
from energypilot.sources.base import Download, Source, listed

SOURCE = Download(
    name="pt-rec-30",
    files=listed(
        "pt_rec_30.json",
        # The commit of CityLearn 3.10.3.
        "https://raw.githubusercontent.com/citylearn-project/CityLearn/bbfdea837ee63d15f924c1790f43b1388c0002b2/"
        "data/datasets/pt_rec_30",
    ),
    license="CC BY 4.0 for what its authors made (https://creativecommons.org/licenses/by/4.0/); each third party keeps its "
    "terms (https://github.com/citylearn-project/CityLearn/blob/v3.10.3/docs/portugal_rec_datasets.md)",
    citation="Fonseca et al.: Synthetic electricity demand and flexibility datasets for Portuguese energy communities, v3.4. "
    "Zenodo. https://doi.org/10.5281/zenodo.24182353 (reserved, still without a page). The cycles of the appliances come from "
    "Murray, D. and Stankovic, L. (2016): REFIT: Electrical Load Measurements (Cleaned). https://doi.org/10.5281/zenodo.5063428",
)
COMPONENT = Component("pt-rec-30", Settings, lambda _: SOURCE)
_contract: Source = SOURCE
