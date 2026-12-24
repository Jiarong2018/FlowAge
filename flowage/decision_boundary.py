"""Mean quadratic model surface and the 0.5 score contour."""

import matplotlib.pyplot as plt
import numpy as np
from contourpy import contour_generator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

from .model import choose_threshold, fit_model


def _overlay_recall(labels, scores):
    threshold = choose_threshold(labels, scores)
    return np.mean(scores[labels == 1] >= threshold)


def compute_decision_boundary(table, n_splits=100, grid_size=300):
    """Fit repeated quadratic models and extract the mean-score contour at 0.5."""
    if n_splits < 1 or grid_size < 2:
        raise ValueError("Use at least one split and at least two points per axis.")
    if "cosine_similarity" not in table:
        raise ValueError("Provide paired measurements or cosine_similarity.")
    age_col = "age" if "age" in table else "birth"
    x = table[[age_col, "cosine_similarity"]].to_numpy(dtype=float)
    y = table["death_mark"].to_numpy(dtype=float)
    if not np.isfinite(x).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Supply finite predictors and both binary outcome classes.")
    if np.any(x[:, 0] > 130) or np.any(x[:, 0] < 0):
        raise ValueError("Supply age in years at the first assessment.")
    if np.any(np.abs(x[:, 1]) > 1) or np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("Both predictors must vary and cosines must lie in [-1, 1].")
    y = y.astype(int)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    padding = 0.05 * np.ptp(x, axis=0)
    low, high = x.min(axis=0) - padding, x.max(axis=0) + padding
    age_grid, cosine_grid = np.meshgrid(
        np.linspace(low[0], high[0], grid_size), np.linspace(low[1], high[1], grid_size)
    )
    grid = np.column_stack((age_grid.ravel(), cosine_grid.ravel()))
    polynomial = PolynomialFeatures(degree=2, include_bias=False)
    grid_features = polynomial.fit_transform(scaler.transform(grid))

    score_sum = np.zeros_like(age_grid)
    best_recall = -1.0

    with threadpool_limits(limits=1):
        for seed in range(n_splits):
            x_train, x_test, y_train, y_test = train_test_split(
                x_scaled, y, test_size=0.2, stratify=y, random_state=seed
            )
            if np.unique(y_test).size != 2 or y_train.sum() < 6:
                raise ValueError(
                    "Each test set needs both classes and SMOTE needs at least six training deaths."
                )
            model = fit_model(x_train, y_train, seed, polynomial)
            scores = model.predict_proba(grid_features)[:, 1]
            score_sum += scores.reshape(age_grid.shape)

            test_scores = model.predict_proba(polynomial.transform(x_test))[:, 1]
            recall = _overlay_recall(y_test, test_scores)
            if recall > best_recall:
                best_recall = recall
                overlay = {
                    "seed": seed,
                    "points": scaler.inverse_transform(x_test),
                    "labels": y_test,
                }

    mean_score = score_sum / n_splits
    boundary = contour_generator(
        x=age_grid[0],
        y=cosine_grid[:, 0],
        z=mean_score,
        name="mpl2014",
        line_type="SeparateCode",
    ).lines(0.5)[0]
    return {
        "age_grid": age_grid,
        "cosine_grid": cosine_grid,
        "mean_score": mean_score,
        "boundary": boundary,
        "overlay": overlay,
    }


def plot_decision_boundary(result, show_points=True):
    """Return the mean surface, its 0.5 contour and optional test observations."""
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    surface = ax.pcolormesh(
        result["age_grid"],
        result["cosine_grid"],
        result["mean_score"],
        shading="auto",
        cmap="viridis",
        vmin=0,
        vmax=1,
        rasterized=True,
    )
    fig.colorbar(surface, ax=ax, label="Mean model score")
    for i, segment in enumerate(result["boundary"]):
        ax.plot(
            segment[:, 0],
            segment[:, 1],
            color="black",
            linewidth=2,
            label="Decision boundary (score = 0.5)" if i == 0 else None,
        )

    if show_points:
        overlay = result["overlay"]
        for status, label, marker, color in [
            (0, "Survived", "o", "#2878B5"),
            (1, "Died", "^", "#E9742B"),
        ]:
            points = overlay["points"][overlay["labels"] == status]
            ax.scatter(
                points[:, 0],
                points[:, 1],
                label=label,
                marker=marker,
                color=color,
                s=34 if status == 0 else 42,
                alpha=0.65 if status == 0 else 0.9,
                edgecolors="white",
                linewidths=0.5,
                zorder=3,
            )
    ax.set_xlabel("Age at first assessment (years)")
    ax.set_ylabel(r"Angular similarity ($\cos\theta$)")
    if show_points or result["boundary"]:
        ax.legend(loc="best")
    return fig
