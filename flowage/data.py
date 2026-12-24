"""Read one complete visit pair, align phenotypes and derive longitudinal features."""

import csv

import numpy as np
import pandas as pd


def age_and_status(table):
    if not table.columns.is_unique:
        raise ValueError("Column names must be unique.")
    age_col = "age" if "age" in table else "birth"
    if age_col not in table or "death_mark" not in table or table.empty:
        raise ValueError("Supply age and death_mark for every participant.")
    age = table[age_col].to_numpy(dtype=float)
    event = table["death_mark"].to_numpy(dtype=float)
    if not np.isfinite(age).all() or np.any((age < 0) | (age > 130)):
        raise ValueError("Expected finite ages in years at the earlier assessment.")
    if not np.isin(event, [0, 1]).all():
        raise ValueError("death_mark must contain only 0 and 1.")
    return age, event.astype(int)


def paired_matrices(pairs):
    """Align coordinates by phenotype name. Keep the original participant order."""
    names = [key[3:] for key in pairs if key.startswith("t1_")]
    later = [key[3:] for key in pairs if key.startswith("t2_")]
    if (
        not pairs.columns.is_unique
        or not names
        or "" in names
        or set(names) != set(later)
    ):
        raise ValueError("Supply one t1_ and one t2_ column for each phenotype.")
    first = pairs[[f"t1_{name}" for name in names]]
    second = pairs[[f"t2_{name}" for name in names]]
    first = first.set_axis(names, axis=1)
    second = second.set_axis(names, axis=1)
    return first, second


def transition_features(v1, v2):
    """Return row-wise delta vectors, Euclidean lengths and full-precision cosines."""
    v1, v2 = np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)
    if v1.ndim != 2 or v1.shape != v2.shape or not v1.size:
        raise ValueError("Expected two aligned, nonempty matrices of shape (n, d).")
    if not np.isfinite(v1).all() or not np.isfinite(v2).all():
        raise ValueError("Both visits must have finite values for all phenotypes.")

    delta_v = v2 - v1
    magnitude = np.linalg.norm(delta_v, axis=1)
    norm1 = np.linalg.norm(v1, axis=1)
    norm2 = np.linalg.norm(v2, axis=1)
    if np.any((norm1 == 0) | (norm2 == 0)):
        raise ValueError(
            "Cosine similarity is undefined for zero-length state vectors."
        )

    dot = np.sum(v1 * v2, axis=1)
    cosine = np.clip(dot / (norm1 * norm2), -1.0, 1.0)
    return delta_v, magnitude, cosine


def feature_table(pairs, decimals=4):
    """Compute all three features, rounding the full-precision cosine only once."""
    first, second = paired_matrices(pairs)
    names = list(first.columns)
    delta_v, magnitude, cosine = transition_features(first, second)
    result = pd.DataFrame(
        delta_v, columns=[f"delta_{name}" for name in names], index=pairs.index
    )
    result["transition_magnitude"] = magnitude
    result["cosine_similarity"] = np.round(cosine, decimals)
    return result


def read_csv(path):
    """Reject repeated headers before pandas can rename them automatically."""
    with open(path, encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or not all(header) or len(header) != len(set(header)):
        raise ValueError("Supply a nonempty CSV with unique, nonempty column names.")
    table = pd.read_csv(path)
    if "eid" in table and (table.eid.isna().any() or not table.eid.is_unique):
        raise ValueError(
            "Expected one row per participant with a unique, complete eid."
        )
    return table


def analysis_table(table, decimals=4):
    """Build the model input. Respect the precision of precomputed features."""
    age, status = age_and_status(table)
    if not any(key.startswith(("t1_", "t2_")) for key in table):
        result = table.copy()
        if "cosine_similarity" in result:
            cosine = result["cosine_similarity"].to_numpy(float)
            if not np.isfinite(cosine).all() or np.any(np.abs(cosine) > 1):
                raise ValueError("Cosines must be finite and between -1 and 1.")
    else:
        result = feature_table(table, decimals=decimals)
    result["age"] = age
    result["death_mark"] = status
    return result
