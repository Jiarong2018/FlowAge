"""Shared sampling, class weights and descriptive threshold selection."""

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight


def fit_model(train, y_train, seed, polynomial=None):
    """Resample training rows before the optional quadratic expansion."""
    if y_train.sum() < 6:
        raise ValueError("SMOTE needs at least six training deaths.")
    if y_train.sum() >= int(0.5 * (y_train == 0).sum()):
        raise ValueError(
            "The source SMOTE ratio requires fewer deaths than half the training controls."
        )
    train, y_train = SMOTE(sampling_strategy=0.5, random_state=seed).fit_resample(
        train, y_train
    )
    train, y_train = RandomUnderSampler(
        sampling_strategy=0.8, random_state=seed
    ).fit_resample(train, y_train)
    weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    custom = {0: weights[0] * 2.0, 1: weights[1] * 0.8}
    model = LogisticRegression(
        class_weight=custom, C=0.3, random_state=seed, max_iter=1000
    )
    if polynomial is not None:
        train = polynomial.transform(train)
    return model.fit(train, y_train)


def choose_threshold(labels, scores, steps=100):
    """Match the original strict improvement and first-tie rules."""
    events = scores[labels == 1]
    controls = scores[labels == 0]
    threshold = 0.5
    max_fn = np.count_nonzero(events < threshold)
    best_fp = np.count_nonzero(controls >= threshold)
    for candidate in np.linspace(0.1, 0.95, steps):
        fn = np.count_nonzero(events < candidate)
        fp = np.count_nonzero(controls >= candidate)
        if fn <= max_fn and fp < best_fp:
            threshold, best_fp = candidate, fp
    return float(threshold)
