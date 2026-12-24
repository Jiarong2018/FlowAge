"""Age-indexed random classification benchmark for two visit pairs."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from matplotlib.ticker import PercentFormatter

from .data import age_and_status


def fit_age_curve(table):
    """Fit the source age-indexed KM curve on a single subcohort."""
    age, event = age_and_status(table)
    return KaplanMeierFitter().fit(
        durations=age, event_observed=event, timeline=range(50, 90)
    )


def _evaluate_curve(km, table, rng, repeats):
    age, event = age_and_status(table)
    curve = km.survival_function_.iloc[:, 0]
    survival = curve.reindex(age).to_numpy(dtype=float)
    matched = np.isfinite(survival)
    survival = survival[matched]
    if survival.size == 0:
        raise ValueError("No participant ages match the KM timeline.")
    dead = event[matched] == 1
    alive = ~dead
    n_dead, n_alive = int(dead.sum()), int(alive.sum())

    values = np.full((repeats, 2), np.nan)
    for r in range(len(values)):
        predicted_death = rng.random_sample(survival.size) > survival
        if n_alive:
            values[r, 0] = np.count_nonzero(~predicted_death & alive) / n_alive
        if n_dead:
            values[r, 1] = np.count_nonzero(predicted_death & dead) / n_dead

    runs = pd.DataFrame(values, columns=["alive_recall", "death_recall"])
    runs.index = pd.RangeIndex(1, len(runs) + 1, name="repetition")
    summary = {
        "n_evaluation": len(event),
        "n_matched": n_alive + n_dead,
        "n_excluded": int((~matched).sum()),
        "n_alive": n_alive,
        "n_dead": n_dead,
        "alive_recall_mean": np.mean(values[:, 0]),
        "alive_recall_sd": np.std(values[:, 0], ddof=0),
        "death_recall_mean": np.mean(values[:, 1]),
        "death_recall_sd": np.std(values[:, 1], ddof=0),
    }
    return runs, summary


def run_km_benchmark(
    table_02, table_12, *, seed=None, source_replay=False, repeats=1000
):
    """Return the summary, repetition-level recalls and fitted curves."""
    if repeats < 1:
        raise ValueError("repeats must be positive.")
    tables = {"12": table_12, "02": table_02}
    rng = np.random.RandomState(seed)
    curves, runs, records = {}, {}, []
    for fit_pair, fit_table in tables.items():
        evaluation_pair = "12" if source_replay else fit_pair
        km = fit_age_curve(fit_table)
        curves[fit_pair] = km
        recalls, stats = _evaluate_curve(km, tables[evaluation_pair], rng, repeats)
        runs[(fit_pair, evaluation_pair)] = recalls
        records.append(
            {
                "fit_pair": fit_pair,
                "evaluation_pair": evaluation_pair,
                "n_fit": len(fit_table),
                **stats,
            }
        )

    summary = pd.DataFrame(records).set_index(["fit_pair", "evaluation_pair"])
    repetitions = pd.concat(runs, names=["fit_pair", "evaluation_pair", "repetition"])
    return {"summary": summary, "repetitions": repetitions, "curves": curves}


def plot_km_curves(result):
    """Plot the two fitted subcohort curves on a shared probability scale."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, pair in zip(axes, ("02", "12")):
        result["curves"][pair].plot_survival_function(
            ax=ax, show_censors=True, color="navy", linewidth=2.5, legend=False
        )
        ax.set(
            xlabel="Age at earlier assessment (years)",
            title=f"Visits {pair[0]}–{pair[1]}",
            xlim=(50, 89),
            ylim=(0, 1.02),
        )
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].set_ylabel("Age-indexed KM estimate")
    return fig
