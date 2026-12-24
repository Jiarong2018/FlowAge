"""Regression and consistency checks on synthetic inputs."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from flowage.cli import main
from flowage.data import (
    analysis_table,
    feature_table,
    paired_matrices,
    read_csv,
    transition_features,
)
from flowage.decision_boundary import compute_decision_boundary
from flowage.demo import synthetic_pair
from flowage.km_benchmark import run_km_benchmark
from flowage.loco_cv import _loco_splits, run_loco_cv
from flowage.model import choose_threshold
from flowage.phenotype_contributions import analyze_pair
from flowage.ukb_main import run_main


class DataTests(unittest.TestCase):
    def test_alignment(self):
        table = pd.DataFrame({"t1_x": [3], "t1_y": [4], "t2_y": [4], "t2_x": [0]})
        row = feature_table(table).iloc[0]
        np.testing.assert_allclose(row, [-3, 0, 3, 0.8])
        with self.assertRaises(ValueError):
            feature_table(table.drop(columns="t2_x"))

    def test_precisions(self):
        raw = synthetic_pair(100)
        full = transition_features(*paired_matrices(raw))[2]
        for dp in (2, 4):
            data = analysis_table(raw, dp)
            np.testing.assert_array_equal(data.cosine_similarity, np.round(full, dp))
            pd.testing.assert_frame_equal(data, analysis_table(data))

    def test_rejects_bad_rows(self):
        for row in ([[0, 0]], [[np.inf, 1]], [[2, np.nan]]):
            with self.assertRaises(ValueError):
                transition_features(row, [[1, 1]])
        for name, value in (("age", 1960), ("death_mark", 2)):
            bad = synthetic_pair(0)
            bad.loc[0, name] = value
            with self.assertRaises(ValueError):
                analysis_table(bad)

    def test_repeated_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.csv"
            source.write_text("age,death_mark,age\n42,1,42\n")
            with self.assertRaises(ValueError):
                read_csv(source)

    def test_rank_counts(self):
        pair = synthetic_pair(100)
        earlier, later = paired_matrices(pair)
        result = analyze_pair(earlier, later, pair.death_mark)
        cosine = transition_features(earlier, later)[2]
        np.testing.assert_allclose(result["contributions"].sum(axis=1), cosine)
        np.testing.assert_array_equal(
            np.sort(result["ranks"].to_numpy(int), axis=1),
            np.tile(np.arange(1, 17), (len(pair), 1)),
        )
        counts = result["counts"]["Deceased"]
        self.assertTrue((counts.sum(axis=1) == pair.death_mark.sum()).all())
        self.assertEqual(counts["≥13"].sum(), 4 * pair.death_mark.sum())

    def test_zero_vector_missing_ranks(self):
        t = synthetic_pair(0)
        a, b = paired_matrices(t)
        a.iloc[0] = 0
        res = analyze_pair(a, b, t.death_mark)
        self.assertTrue(res["ranks"].iloc[0].isna().all())
        self.assertEqual(
            sum(v.iloc[0].sum() for v in res["counts"].values()), len(t) - 1
        )


class EvaluationTests(unittest.TestCase):
    def test_threshold_first_strict_improvement(self):
        labels = np.array([1, 0, 0])
        scores = np.array([0.8, 0.7, 0.99])
        grid = np.linspace(0.1, 0.95, 100)
        self.assertEqual(choose_threshold(labels, scores), grid[grid > 0.7][0])
        self.assertEqual(choose_threshold(labels, np.array([0.55, 0.7, 0.99])), 0.5)

    def test_main(self):
        data = analysis_table(synthetic_pair(100))
        rows, summary, diagnostic = run_main(data, repeats=3)
        np.testing.assert_allclose(summary["sd"], rows.std(ddof=0))
        self.assertTrue((rows.alive_recall >= rows.alive_recall_at_05).all())
        self.assertTrue((rows.dead_recall >= rows.dead_recall_at_05).all())
        self.assertEqual(diagnostic[0]["seed"], 42)
        self.assertEqual(len(diagnostic[1]), 32)
        self.assertTrue((rows[["tp", "tn", "fp", "fn"]].sum(axis=1) == 32).all())

    def test_loco(self):
        data = analysis_table(synthetic_pair(100), 2)
        y = data.death_mark.to_numpy()
        held = []
        for train, test in _loco_splits(y):
            self.assertFalse(train[test].any())
            self.assertEqual(len(set(test)), 11)
            self.assertEqual(y[test].sum(), 1)
            held.append(test[0])
        np.testing.assert_array_equal(held, np.flatnonzero(y))
        folds, summary = run_loco_cv(data)
        self.assertEqual(len(folds), 3 * y.sum())
        self.assertTrue(folds.death_recall.isin([0, 1]).all())
        self.assertEqual(
            summary.loc["cosine_similarity", ("mean", "death_recall")], 5 / 16
        )

    def test_boundary(self):
        result = compute_decision_boundary(
            analysis_table(synthetic_pair(100), 2), n_splits=2, grid_size=32
        )
        scores = result["mean_score"]
        self.assertEqual(scores.shape, (32, 32))
        self.assertTrue(((0 <= scores) & (scores <= 1)).all())
        self.assertIn(result["overlay"]["seed"], (0, 1))
        self.assertTrue(len(result["boundary"]) >= 1)

    def test_age_grid_and_replay(self):
        a = pd.DataFrame(
            {"age": [49, 50, 50.5, 70, 89, 90], "death_mark": [0, 0, 1, 0, 1, 0]}
        )
        b = synthetic_pair(101)
        result = run_km_benchmark(a, b, seed=42, repeats=8)
        self.assertEqual(result["summary"].loc[("02", "02"), "n_matched"], 3)
        pd.testing.assert_frame_equal(
            result["repetitions"],
            run_km_benchmark(a, b, seed=42, repeats=8)["repetitions"],
        )
        replay = run_km_benchmark(a, b, seed=42, repeats=8, source_replay=True)
        self.assertEqual(replay["summary"].loc[("02", "12"), "n_evaluation"], len(b))

    def test_feature_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair.csv"
            output = Path(tmp) / "out"
            synthetic_pair(100).assign(eid=np.arange(160)).to_csv(path, index=False)
            main(["features", "--input", str(path), "--out", str(output)])
            data = pd.read_csv(output / "features.csv")
            self.assertNotIn("eid", data)
            self.assertEqual(len(data), 160)
            info = json.loads((output / "run.json").read_text())
            self.assertEqual(info["settings"], {"command": "features"})


if __name__ == "__main__":
    unittest.main()
