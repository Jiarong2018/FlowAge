# Analysis and output reference

## Longitudinal features

For paired phenotype vectors $V_1$ and $V_2$, the transition vector is $\Delta V = V_2 - V_1$, the magnitude is $\lVert\Delta V\rVert_2$, and angular similarity is

$$
\cos\theta = \frac{V_1\cdot V_2}{\lVert V_1\rVert_2\lVert V_2\rVert_2}.
$$

The calculation uses supplied coordinates. Rescaling or recentering before feature calculation can change the cosine. For paired inputs each command computes the cosine directly at full precision, then rounds once.

| Analysis | Cosine precision | Seeds and defaults |
| --- | --- | --- |
| Main and optional feature export | 4 decimals | Splits 0–99, diagnostic split 42 |
| LOCO-CV | 2 decimals | Held-out death's zero-based row position for controls, 0 for classifier and sampling |
| Decision boundary | 2 decimals | Splits 0–99, 300 × 300 grid |
| Contributions | Full precision | Deterministic ranks for a given input order and numerical environment |
| Age benchmark | Unused | 1,000 random classifications, CLI seed 42 |

Use the following optional command to export one row per participant. It writes age, outcome, each `delta_<name>`, `transition_magnitude` and `cosine_similarity` in input row order. Treat the exported file as sensitive.

```bash
flowage features --input results/demo/synthetic/pair02.csv --out results/features
```

## Shared classifier

The code standardizes predictor columns across the full subcohort before creating splits, preserving the source procedure. Test observations therefore contribute to the scaling parameters. On training rows only, SMOTE targets a minority-to-majority ratio of 0.5 and random undersampling targets 0.8. Logistic regression uses $C=0.3$, at most 1,000 iterations and balanced weights recomputed after resampling, multiplied by 2.0 for class 0 and 0.8 for class 1.

The source threshold procedure starts at 0.5. It scans a grid from 0.1 to 0.95 and accepts a candidate only when false positives strictly decrease and false negatives do not exceed the count at 0.5. This uses test outcomes. Adjusted metrics describe the evaluated sample and can be optimistic. Fixed-threshold metrics contain `_at_05` in their names. They avoid threshold selection using the test outcomes, but full-sample scaling remains. The class weights and resampling affect the score scale. Interpret scores as classification scores without absolute risk calibration.

## Repeated evaluation

The main classifier uses chronological age and angular similarity. It uses stratified 80/20 splits with 100 threshold candidates per split. `splits.csv` contains one row per seed. `summary.csv` reports the mean and population standard deviation (ddof = 0). Split variability reflects repeated sampling from a shared cohort.

- `alive_recall` is specificity. `dead_recall` is sensitivity. LOCO and KM use the label `death_recall` for sensitivity.
- The main confusion counts, MCC, F1, balanced accuracy and accuracy use the adjusted threshold. ROC AUC and PR AUC use continuous scores. PR AUC uses trapezoidal integration. `pr_fold_over_prevalence` divides PR AUC by the event fraction in the test set.
- `seed_42.csv` and `diagnostics.pdf` describe the same prespecified test split, even if `--repeats` is less than 43.

## Leave-one-case-out cross-validation

Each death is evaluated exactly once with ten controls sampled without replacement within the fold. Controls may recur across folds. All feature sets share the same test participants. The threshold scan uses 200 candidates. `folds.csv` reports each model and fold. `summary.csv` reports means and population SDs.

The mean of the binary fold sensitivities gives the fraction of deaths identified. Precision depends on the 1:10 composition. A fold with no predicted deaths contributes zero precision. The summary averages precision over folds.

## Quadratic decision boundary

After resampling, the model expands standardized age $a$ and cosine $c$ to $(a,c,a^2,ac,c^2)$. A common grid spans the observed predictor ranges with 5% padding on each side. Padding can extend beyond the feasible cosine range. Interpret the surface within the observed region.

`surface.npz` contains `age_grid`, `cosine_grid` and `mean_score`. The boundary in `contour.csv` is the 0.5 contour of the pointwise mean score. Each segment has a separate index. A header-only file indicates no crossing within the grid.

The optional `--show-points` recreates the source overlay using the first split with maximum adjusted death recall. Its seed is recorded in `overlay_seed.txt`. This descriptive selection has no effect on the mean surface. The CLI hides points by default.

## Phenotype contributions

The signed contribution of coordinate $j$ is $V_{1j}V_{2j}/(\lVert V_1\rVert_2\lVert V_2\rVert_2)$. Summing over coordinates gives the full-precision cosine. The largest absolute contribution receives rank 1. Reversed NumPy argsort assigns distinct positions to ties, as in the source analysis.

`counts_alive.csv` and `counts_deceased.csv` pool ranks 13–16 in one column. Heatmaps use separate count scales. The standalone contribution command treats zero-length vectors as missing ranks and excludes those rows from the counts. The model feature builder rejects zero-length vectors. Use `--individual` only when participant-level contributions and unpooled ranks are needed locally.

## Age-indexed Kaplan–Meier benchmark

The estimator takes earlier assessment age as duration and subsequent recorded death as the event indicator. All supplied rows contribute to fitting. Only exact matches to the integer grid 50–89 enter evaluation. A participant receives a positive prediction when a uniform random draw exceeds the fitted curve value at that age. A class with no matched rows has undefined recall.

By default, fitting and evaluation use the same subcohort. The variability reflects random classification with the fitted curve held fixed. Assessment age does not measure time to death or censoring. These results cannot establish survival to a particular age or calibrated post-assessment risk.

| Setting | First comparison | Second comparison |
| --- | --- | --- |
| Default | Fit 1–2, evaluate 1–2 | Fit 0–2, evaluate 0–2 |
| `--source-replay` | Fit 1–2, evaluate 1–2 | Fit 0–2, evaluate 1–2 |

Replay reproduces the historical cross-subcohort evaluation. Both `summary.csv` and `repetitions.csv` identify the fitting and evaluation pairs. The Python API retains the source default `seed=None`. The CLI supplies `--seed 42` for reproducibility. This option affects only the KM draws.

## Verification

The package was compared with the five source notebooks using two synthetic visit pairs on Python 3.12. Checks covered 100 main splits, all original LOCO metrics, surface grids and contour coordinates, the selected overlay, contribution matrices, ranks and counts, and 1,000 KM repetitions in both modes with a common seed. The original numerical outputs matched in the tested environment. Synthetic checks do not establish performance in UKB.
