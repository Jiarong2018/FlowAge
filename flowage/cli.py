"""Command-line entry points for a single pair, a benchmark, or a complete run."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import __version__
from .data import analysis_table, paired_matrices, read_csv
from .decision_boundary import compute_decision_boundary, plot_decision_boundary
from .demo import synthetic_pair
from .km_benchmark import plot_km_curves, run_km_benchmark
from .loco_cv import run_loco_cv
from .phenotype_contributions import analyze_pair, plot_rank_counts
from .ukb_main import diagnostics, run_main

PAIRS = ("02", "12")
SINGLE = ("features", "main", "loco", "boundary", "contributions")


def save_plot(fig, directory, name):
    try:
        for suffix in ("pdf", "png"):
            fig.savefig(directory / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    finally:
        plt.close(fig)


def run_pair(action, table, directory, pair, args):
    directory.mkdir(parents=True, exist_ok=True)
    if action == "contributions":
        if "death_mark" not in table:
            raise ValueError("Provide death_mark for contribution summaries.")
        result = analyze_pair(*paired_matrices(table), table["death_mark"])
        for group, counts in result["counts"].items():
            counts.to_csv(
                directory / f"counts_{group.lower()}.csv", index_label="phenotype"
            )
        if args.individual:
            for key in ("contributions", "ranks"):
                result[key].to_csv(directory / f"{key}.csv", index=False)
        save_plot(plot_rank_counts(result, pair), directory, "rank_counts")
        return

    decimals = 2 if action in ("loco", "boundary") else 4
    if action == "features" and not any(c.startswith("t1_") for c in table):
        raise ValueError("features requires paired t1_ and t2_ columns.")
    data = analysis_table(table, decimals)
    if action == "features":
        data.to_csv(directory / "features.csv", index=False)
    elif action == "main":
        runs, summary, diagnostic = run_main(data, args.repeats)
        runs.to_csv(directory / "splits.csv")
        summary.to_csv(directory / "summary.csv", index_label="metric")
        pd.DataFrame([diagnostic[0]]).to_csv(directory / "seed_42.csv", index=False)
        save_plot(
            diagnostics(*diagnostic, title="Age and angular similarity  |  Seed 42"),
            directory,
            "diagnostics",
        )
    elif action == "loco":
        folds, summary = run_loco_cv(data)
        folds.to_csv(directory / "folds.csv")
        summary.columns = [f"{metric}_{stat}" for stat, metric in summary.columns]
        summary.to_csv(directory / "summary.csv")
    elif action == "boundary":
        result = compute_decision_boundary(data, args.repeats, args.grid_size)
        np.savez_compressed(
            directory / "surface.npz",
            **{key: result[key] for key in ("age_grid", "cosine_grid", "mean_score")},
        )
        coords = [
            (i, age, cosine)
            for i, segment in enumerate(result["boundary"])
            for age, cosine in segment
        ]
        pd.DataFrame(coords, columns=["segment", "age", "cosine_similarity"]).to_csv(
            directory / "contour.csv", index=False
        )
        show = args.show_points
        if show:
            (directory / "overlay_seed.txt").write_text(
                str(result["overlay"]["seed"]) + "\n"
            )
        save_plot(
            plot_decision_boundary(result, show_points=show), directory, "boundary"
        )


def run_km(tables, directory, args):
    directory.mkdir(parents=True, exist_ok=True)
    result = run_km_benchmark(
        tables["02"],
        tables["12"],
        seed=args.seed,
        source_replay=args.source_replay,
        repeats=args.km_repeats,
    )
    for key in ("summary", "repetitions"):
        result[key].to_csv(directory / f"{key}.csv")
    curves = pd.concat(
        {key: km.survival_function_.iloc[:, 0] for key, km in result["curves"].items()},
        axis=1,
    )
    curves.to_csv(directory / "curves.csv", index_label="age")
    save_plot(plot_km_curves(result), directory, "curves")


def parser():
    p = argparse.ArgumentParser(prog="flowage", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_text in {
        "demo": "Generate two synthetic CSVs and run all analyses.",
        "all": "Run all five analyses on two paired CSVs.",
        "features": "Export one row per participant with all transition features.",
        "main": "Run the repeated age and cosine classifier.",
        "loco": "Evaluate available features by leave-one-case-out CV.",
        "boundary": "Estimate the mean quadratic score surface.",
        "contributions": "Count absolute contribution ranks by outcome.",
        "km": "Run the two-subcohort age-indexed benchmark.",
    }.items():
        cmd = sub.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument(
            "--out", type=Path, required=True, help="New or empty output directory."
        )
        if name in SINGLE:
            cmd.add_argument(
                "--input", type=Path, required=True, help="CSV for a single visit pair."
            )
        elif name != "demo":
            for pair in PAIRS:
                cmd.add_argument(
                    f"--pair{pair}",
                    type=Path,
                    required=True,
                    help=f"Visits {pair[0]}–{pair[1]} CSV.",
                )
        if name == "contributions":
            cmd.add_argument(
                "--pair", choices=PAIRS, required=True, help="Pair label for heatmaps."
            )
        if name in ("demo", "all", "main", "boundary"):
            cmd.add_argument(
                "--repeats",
                type=int,
                default=100,
                help="Stratified splits (default 100).",
            )
        if name in ("demo", "all", "boundary"):
            cmd.add_argument(
                "--grid-size",
                type=int,
                default=300,
                help="Points per axis (default 300).",
            )
            cmd.add_argument(
                "--show-points",
                action="store_true",
                help="Overlay participant points from the selected test split.",
            )
        if name in ("demo", "all", "contributions"):
            cmd.add_argument(
                "--individual",
                action="store_true",
                help="Also export per-row contributions and ranks.",
            )
        if name in ("demo", "all", "km"):
            cmd.add_argument(
                "--seed", type=int, default=42, help="KM draws only (default 42)."
            )
            cmd.add_argument(
                "--km-repeats", type=int, default=1000, help="KM draws (default 1000)."
            )
            cmd.add_argument(
                "--source-replay",
                action="store_true",
                help="Evaluate both curves on visits 1–2.",
            )
    return p


def execute(args):
    out = args.out
    for name in ("repeats", "km_repeats", "grid_size"):
        minimum = 2 if name == "grid_size" else 1
        if getattr(args, name, minimum) < minimum:
            raise ValueError(f"{name} must be at least {minimum}.")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(
            "Choose a new or empty output directory to avoid mixing results."
        )
    if args.command in SINGLE:
        table = read_csv(args.input)
        run_pair(args.command, table, out, getattr(args, "pair", None), args)
    else:
        if args.command == "demo":
            inputs = out / "synthetic"
            inputs.mkdir(parents=True)
            for i, pair in enumerate(PAIRS):
                synthetic_pair(100 + i).to_csv(inputs / f"pair{pair}.csv", index=False)
            tables = {pair: read_csv(inputs / f"pair{pair}.csv") for pair in PAIRS}
        else:
            tables = {pair: read_csv(getattr(args, f"pair{pair}")) for pair in PAIRS}
        if args.command == "km":
            run_km(tables, out, args)
        else:
            for table in tables.values():
                if paired_matrices(table)[0].shape[1] != 16:
                    raise ValueError(
                        "The full workflow requires 16 paired phenotypes for contribution ranks."
                    )
            for pair, table in tables.items():
                for action in ("main", "loco", "boundary", "contributions"):
                    print(f"Visits {pair[0]}–{pair[1]} | {action}", flush=True)
                    run_pair(action, table, out / pair / action, pair, args)
            run_km(tables, out / "km", args)

    packages = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "imbalanced-learn",
        "lifelines",
        "matplotlib",
        "contourpy",
        "seaborn",
        "threadpoolctl",
    )
    settings = {
        key: value for key, value in vars(args).items() if not isinstance(value, Path)
    }
    metadata = {
        "flowage": __version__,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in packages},
        "settings": settings,
    }
    (out / "run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Results written to {out}")


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        execute(args)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
