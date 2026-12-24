"""Generate artificial visit pairs for workflow tests. No cohort records are used."""

import numpy as np
import pandas as pd


def synthetic_pair(seed):
    """Make 160 paired observations with 16 abstract, unitless coordinates."""
    rng = np.random.default_rng(seed)
    n = 160
    age = rng.integers(45, 81, size=n)
    first = rng.normal(2.5, 0.8, size=(n, 16))
    noise = rng.uniform(0.15, 1.8, size=n)
    second = first + noise[:, None] * rng.normal(size=first.shape)
    score = (age - 60) / 14 + noise * 1.3 + rng.normal(size=n)
    status = (score >= np.quantile(score, 0.90)).astype(int)
    table = pd.DataFrame({"age": age, "death_mark": status})
    for visit, matrix in (("t1", first), ("t2", second)):
        for i, values in enumerate(matrix.T, start=1):
            table[f"{visit}_p{i:02d}"] = np.round(values, 5)
    return table
