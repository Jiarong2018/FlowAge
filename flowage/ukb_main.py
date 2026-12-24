"""Repeated stratified evaluation of age and angular similarity."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .model import choose_threshold, fit_model


def model_arrays(table):
    if "cosine_similarity" not in table:
        raise ValueError("Provide paired measurements or cosine_similarity.")
    fields = ["age", "cosine_similarity", "death_mark"]
    data = table[fields].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("All model inputs must be finite.")
    if not data["cosine_similarity"].between(-1, 1).all():
        raise ValueError("Cosine similarity must be in [-1, 1].")
    if set(data.death_mark.unique()) != {0, 1}:
        raise ValueError("death_mark must contain both 0 and 1 only.")
    return data[["age", "cosine_similarity"]].to_numpy(float), data.death_mark.to_numpy(
        int
    )


def split_scores(x, y, seed):
    """Fit the classifier on the training split and score the test split."""
    train, test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=seed
    )
    if len(np.unique(y_test)) != 2 or y_train.sum() < 6:
        raise ValueError(
            "Need both test classes and at least six training deaths for SMOTE."
        )
    model = fit_model(train, y_train, seed)
    return y_test, model.predict_proba(test)[:, 1]


def evaluate_split(x, y, seed):
    """Compute all metrics from a single consistent set of test predictions."""
    labels, prob = split_scores(x, y, seed)
    threshold = choose_threshold(labels, prob)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    tn0, fp0, fn0, tp0 = confusion_matrix(labels, prob >= 0.5, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(labels, prob)
    area = auc(recall, precision)
    row = {
        "seed": seed,
        "threshold": threshold,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "alive_recall": tn / (tn + fp),
        "dead_recall": tp / (tp + fn),
        "alive_recall_at_05": tn0 / (tn0 + fp0),
        "dead_recall_at_05": tp0 / (tp0 + fn0),
        "roc_auc": roc_auc_score(labels, prob),
        "pr_auc": area,
        "prevalence": labels.mean(),
        "pr_fold_over_prevalence": area / labels.mean(),
        "mcc": matthews_corrcoef(labels, pred),
        "f1": f1_score(labels, pred),
        "balanced_accuracy": balanced_accuracy_score(labels, pred),
        "accuracy": (tn + tp) / len(labels),
    }
    return row, labels, prob


def diagnostics(row, labels, prob, title):
    """Show a single split, never a pooled or best-performing iteration."""
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), layout="constrained")
    fig.suptitle(title, fontsize=13, fontweight="bold", color="#18364c")
    left, middle, right = axes
    matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    left.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
    for (i, j), value in np.ndenumerate(matrix):
        left.text(
            j,
            i,
            str(value),
            ha="center",
            va="center",
            fontsize=14,
            color="white" if value > matrix.max() * 0.55 else "#18364c",
        )
    left.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Alive", "Dead"],
        yticklabels=["Alive", "Dead"],
        xlabel="Predicted",
        ylabel="Observed",
        title=f"Threshold = {row['threshold']:.3f}",
    )
    fpr, tpr, _ = roc_curve(labels, prob)
    middle.plot([0, 1], [0, 1], color="#8b9da5", ls="--")
    middle.plot(fpr, tpr, color="#216293", lw=2)
    middle.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=f"ROC AUC = {row['roc_auc']:.3f}",
    )
    precision, recall, _ = precision_recall_curve(labels, prob)
    right.axhline(row["prevalence"], color="#8b9da5", ls="--", label="Prevalence")
    right.plot(recall, precision, color="#087b72", lw=2)
    right.set(
        xlabel="Recall", ylabel="Precision", title=f"PR AUC = {row['pr_auc']:.3f}"
    )
    right.legend(frameon=False, loc="upper right")
    for ax in (middle, right):
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal")
        ax.spines[["right", "top"]].set_visible(False)
    return fig


def run_main(table, repeats=100):
    """Return split metrics, summary and a separate seed-42 diagnostic tuple."""
    if repeats < 1:
        raise ValueError("repeats must be positive.")
    x, y = model_arrays(table)
    x_scaled = StandardScaler().fit_transform(x)
    with threadpool_limits(limits=1):
        rows = [evaluate_split(x_scaled, y, seed)[0] for seed in range(repeats)]
        diagnostic = evaluate_split(x_scaled, y, 42)
    runs = pd.DataFrame(rows).set_index("seed")
    summary = pd.DataFrame({"mean": runs.mean(), "sd": runs.std(ddof=0)})
    return runs, summary, diagnostic
