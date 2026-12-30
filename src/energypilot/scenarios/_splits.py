"""Who belongs to each split: homes, cars, appliances, rows and seeds. It was decided before any training.

``splits.json`` keeps the Spanish names of the study that made it, because its fingerprints were computed with them.
"""

import json
from pathlib import Path
from typing import Any, Literal

type Part = Literal["train", "validation", "test"]

SPLITS: dict[str, dict[str, Any]] = json.loads(Path(__file__).with_name("splits.json").read_text(encoding="utf-8"))
SEEDS: dict[Part, range] = {"train": range(10_000), "validation": range(10_000, 20_000), "test": range(50_000, 100_000)}
_NAMES: dict[Part, str] = {"train": "entrenamiento", "validation": "validacion", "test": "prueba"}


def homes_2022(part: Part) -> tuple[int, ...]:
    """Numbers of the buildings of 2022. Those with a broken sun or demand are in none."""
    return tuple(SPLITS["viviendas_2022"][_NAMES[part]])


def blocks_2022(part: Part) -> tuple[tuple[int, int], ...]:
    """First row and one past the last of each month."""
    return tuple((first, last) for first, last in SPLITS["tiempo_2022"][_NAMES[part]])


def car_users(part: Part) -> tuple[str, ...]:
    return tuple(SPLITS["coches_noruega"][_NAMES[part]])


def appliance_members(part: Part) -> tuple[str, ...]:
    return tuple(SPLITS["aparatos_pt_rec_30"][_NAMES[part]])


def cycles_year(part: Part) -> int:
    """The year whose cycles run the appliances: that of the Portuguese data for the test is another one."""
    return 2024 if part == "test" else 2023
