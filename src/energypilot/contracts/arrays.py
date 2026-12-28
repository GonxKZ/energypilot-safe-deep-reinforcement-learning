"""Array aliases, axis letters and units shared by the whole package.

Axes: G scenarios, T time rows, N copies run in parallel, B homes of a community, D flexible devices of a home,
U = 1 + D units of a home (the battery first), H forecast rows, M service budgets, S networks trained together,
F observation features, A action numbers.
Units: kW for mean power over a row, kWh for energy, hours for time. Power is positive when it takes energy from the
grid (charging, importing) and negative when it gives it back.
"""

import numpy as np
from numpy.typing import NDArray

type Floats = NDArray[np.float64]
type Floats32 = NDArray[np.float32]
type Ints = NDArray[np.int64]
type Bools = NDArray[np.bool_]
