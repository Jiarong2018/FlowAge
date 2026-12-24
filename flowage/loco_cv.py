"""Leave one death and ten survivors out in each fold."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .model import choose_threshold, fit_model


def _loco_splits(y):
    deaths = np.flatnonzero(y == 1)
    survivors = np.flatnonzero(y == 0)
    if len(deaths) < 7:
        raise ValueError(
            "SMOTE requires at least six deaths remaining in each training set."
        )
    if (len(survivors) - 10) // 2 <= len(deaths) - 1:
        raise ValueError(
            "Too few survivors for the 10 held-out controls and the 0.5 SMOTE ratio."
        )

    for d in deaths:
        rng = np.random.RandomState(int(d))
        controls = rng.choice(survivors, size=10, replace=False)
        test = np.r_[d, controls]
        train = np.ones(len(y), dtype=bool)
        train[test] = False
        yield train, test


def _fold_metrics(labels, scores):
    threshold = choose_threshold(labels, scores, steps=200)
    tn0, fp0, fn0, tp0 = confusion_matrix(labels, scores >= 0.5, labels=[0, 1]).ravel()
    tn, fp, fn, tp = confusion_matrix(
        labels, scores >= threshold, labels=[0, 1]
    ).ravel()
    return {
        "threshold": threshold,
        "alive_recall_at_05": tn0 / (tn0 + fp0),
        "death_recall_at_05": tp0 / (tp0 + fn0),
        "death_precision_at_05": tp0 / (tp0 + fp0) if tp0 + fp0 else 0.0,
        "alive_recall": tn / (tn + fp),
        "death_recall": tp / (tp + fn),
        "death_precision": tp / (tp + fp) if tp + fp else 0.0,
    }


def run_loco_cv(table, delta_columns=None):
    """Evaluate each supplied longitudinal feature set separately for one visit pair."""
    if not table.columns.is_unique or "death_mark" not in table:
        raise ValueError("Supply unique column names and a death_mark column.")
    age = "age" if "age" in table else "birth"
    if age not in table:
        raise ValueError("Supply chronological age at the earlier visit.")
    ages = table[age].to_numpy(dtype=float)
    if not np.isfinite(ages).all() or np.any((ages < 0) | (ages > 130)):
        raise ValueError("Supply age in years, not year of birth.")
    y = table["death_mark"].to_numpy()
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("death_mark must contain both 0 and 1 and no other values.")
    y = y.astype(int)

    if delta_columns is None:
        delta_columns = [c for c in table if str(c).startswith("delta_")]
    if isinstance(delta_columns, str):
        raise TypeError(
            "delta_columns must be an ordered list of transition-vector columns."
        )
    delta_columns = list(delta_columns)
    reserved = {
        "age",
        "birth",
        "death_mark",
        "eid",
        "cosine_similarity",
        "transition_magnitude",
        "vector length",
    }
    if (
        len(delta_columns) != len(set(delta_columns))
        or reserved.intersection(delta_columns)
        or not set(delta_columns).issubset(table.columns)
    ):
        raise ValueError(
            "Supply distinct transition-vector columns present in the input."
        )

    models = {}
    if "cosine_similarity" in table:
        models["cosine_similarity"] = [age, "cosine_similarity"]
    if delta_columns:
        models["transition_vector"] = [age, *delta_columns]
    magnitude = (
        "transition_magnitude" if "transition_magnitude" in table else "vector length"
    )
    if magnitude in table:
        models["transition_magnitude"] = [age, magnitude]
    if not models:
        raise ValueError("Supply at least one longitudinal feature set.")

    predictors = {}
    for name, columns in models.items():
        x = table[columns].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite values in {name}.")
        predictors[name] = StandardScaler().fit_transform(x)

    rows = []
    with threadpool_limits(limits=1):
        for fold, (train, test) in enumerate(_loco_splits(y), start=1):
            for name, x in predictors.items():
                model = fit_model(x[train], y[train], seed=0)
                scores = model.predict_proba(x[test])[:, 1]
                rows.append(
                    {"model": name, "fold": fold, **_fold_metrics(y[test], scores)}
                )

    folds = pd.DataFrame(rows).set_index(["model", "fold"]).sort_index()
    metrics = ["alive_recall", "death_recall", "death_precision"]
    metrics += [f"{key}_at_05" for key in metrics]
    grouped = folds[metrics].groupby(level="model")
    summary = pd.concat({"mean": grouped.mean(), "sd": grouped.std(ddof=0)}, axis=1)
    return folds, summary
