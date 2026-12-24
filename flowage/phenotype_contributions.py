"""Signed cosine contributions and within-participant absolute ranks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def rank_contributions(earlier, later):
    """Return signed contributions and within-participant ranks in phenotype order."""
    if not earlier.index.equals(later.index) or not earlier.columns.equals(
        later.columns
    ):
        raise ValueError(
            "Both visits must have identical participant and phenotype order."
        )
    if earlier.empty or not earlier.index.is_unique or not earlier.columns.is_unique:
        raise ValueError(
            "Supply a nonempty matrix with unique participants and phenotypes."
        )
    if earlier.shape[1] != 16:
        raise ValueError(
            "The UKB analysis requires 16 phenotype columns at each visit."
        )

    x = earlier.to_numpy(dtype=float)
    y = later.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("The paired phenotype matrices must be complete and finite.")

    contributions = np.full(x.shape, np.nan)
    ranks = np.full(x.shape, np.nan)
    positions = np.arange(1, x.shape[1] + 1)
    for i, (first, second) in enumerate(zip(x, y)):
        norm1, norm2 = np.linalg.norm(first), np.linalg.norm(second)
        if not (np.isfinite(norm1) and np.isfinite(norm2)) or norm1 == 0 or norm2 == 0:
            continue
        contributions[i] = (first * second) / (norm1 * norm2)
        order = np.argsort(np.abs(contributions[i]))[::-1]
        ranks[i, order] = positions

    return (
        pd.DataFrame(contributions, index=earlier.index, columns=earlier.columns),
        pd.DataFrame(ranks, index=earlier.index, columns=earlier.columns).astype(
            "Int64"
        ),
    )


def rank_counts(ranks):
    """Count ranks 1 through 12 separately and pool the remaining positions."""
    values = ranks.dropna(how="all").to_numpy(dtype=int)
    counts = np.column_stack(
        [(values == k).sum(axis=0) for k in range(1, 13)] + [(values >= 13).sum(axis=0)]
    )
    return pd.DataFrame(counts, index=ranks.columns, columns=[*range(1, 13), "≥13"])


def analyze_pair(earlier, later, death_mark):
    """Keep the full rank matrix and outcome-specific results for one visit pair."""
    if not earlier.index.equals(death_mark.index) or not death_mark.isin([0, 1]).all():
        raise ValueError(
            "death_mark must contain 0 or 1 for each participant in visit order."
        )

    contributions, ranks = rank_contributions(earlier, later)
    groups = {
        "Deceased": ranks.loc[death_mark == 1],
        "Alive": ranks.loc[death_mark == 0],
    }
    return {
        "contributions": contributions,
        "ranks": ranks,
        "group_ranks": groups,
        "counts": {label: rank_counts(group) for label, group in groups.items()},
    }


def plot_rank_counts(result, pair):
    """Draw one count heatmap per outcome group without participant identifiers."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained")
    fig.suptitle(
        f"Phenotype contribution ranks  |  Visits {pair[0]}–{pair[1]}", fontsize=15
    )
    for ax, (label, counts) in zip(axes, result["counts"].items()):
        n = int(counts.iloc[0].sum())
        sns.heatmap(
            counts,
            ax=ax,
            cmap="YlGnBu",
            vmin=0,
            vmax=max(1, counts.to_numpy().max()),
            linewidths=0.5,
            cbar_kws={"label": "Participant count"},
            xticklabels=True,
            yticklabels=True,
        )
        ax.set(
            title=f"{label} (n = {n})", xlabel="Absolute contribution rank", ylabel=""
        )
        ax.tick_params(axis="both", labelrotation=0)
    return fig


def run_analysis(paired_visits):
    """Analyze both visit pairs and return results. Use plot_rank_counts separately."""
    results = {}
    for pair in ("02", "12"):
        results[pair] = analyze_pair(*paired_visits[pair])
    return results
