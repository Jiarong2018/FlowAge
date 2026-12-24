# Preparing paired assessments

The analysis starts with one UTF-8 CSV per assessment pair. The demo writes two working examples in `results/demo/synthetic/`. The synthetic columns `p01` through `p16` are arbitrary coordinates.

## Before running FlowAge

1. Link visits by participant identifier and retain one complete, chronologically ordered pair per participant. Check assessment dates for the intended elapsed interval. The codes `02` and `12` identify visit pairs 0–2 and 1–2.
2. Determine eligibility for the three-year landmark using the final assessment date, date of death and available follow-up. Exclude deaths before the landmark and verify observation through the landmark. Apply the study's follow-up cutoff and event definition before export. Registry membership alone cannot establish eligibility.
3. Use consistent units, phenotype definitions, coordinate origins and measurement scales at both visits. Preserve participant order for the fold sampling procedure. Do not place identifiers, age or outcomes inside phenotype vectors.
4. Export numeric values with unique column names. No imputation takes place. Keep original source files and any linkage keys outside the public repository.

## Columns

| Column | Meaning |
| --- | --- |
| `age` | Age in years at the earlier assessment. The source approximated age by subtracting birth year from 2008 for 0–2 and from 2012 for 1–2. The legacy alias `birth` must already contain age in years. |
| `death_mark` | 1 for a qualifying death during subsequent follow-up, 0 for no recorded death during observed follow-up |
| `t1_<name>` | Earlier measurement of each phenotype |
| `t2_<name>` | Later measurement with the same suffix |
| `eid` | Optional. If present, the CSV reader checks completeness and uniqueness. The analyses do not use it as a predictor. |

The order of `t1_` columns determines phenotype order. The parser aligns `t2_` columns by suffix. Both visits must have the same set of suffixes. For example, `t1_calcium` pairs with `t2_calcium`. The parser cannot check that the values refer to the intended measurements.

## UKB panel in the source analyses

| Position | Measurement |
| --- | --- |
| 1–2 | Calcium, vitamin D |
| 3–4 | Heel bone mineral density, right then left |
| 5–6 | Ankle spacing width, left then right |
| 7–9 | Forced vital capacity, weight, body mass index |
| 10–11 | Systolic and diastolic blood pressure |
| 12–13 | Peak expiratory flow, forced expiratory volume |
| 14–15 | Grip strength, left then right |
| 16 | Pulse rate |

The contribution analysis requires exactly 16 coordinates. For other panel sizes, run `main`, `loco`, `boundary` or `features` separately. Document changes to the panel or units when comparing results.

## Other accepted inputs

- **KM benchmark** requires only age and outcome for each pair. Only exact integer ages 50–89 enter the recall denominators. Inspect `n_matched` and `n_excluded` in the summary.
- **Contributions** requires both sets of 16 coordinates and the outcome. Age is optional for this command.
- **Main and boundary** also accept age, outcome and a precomputed `cosine_similarity` in [−1, 1].
- **LOCO-CV** accepts age, outcome and any subset of `cosine_similarity`, `transition_magnitude` (alias `vector length`) and `delta_<name>` columns. Only include actual phenotype differences under the `delta_` prefix.

When both paired and precomputed measurements are supplied, paired columns take precedence. Precomputed inputs without paired columns retain the supplied cosine precision. For the source rounding conventions, pass the paired file directly to each command. A four-decimal feature export is suitable for the main analysis.

## Common input errors

The classifiers require both classes in the test split, at least six training deaths for SMOTE, and a training death count strictly below half the training control count rounded down. LOCO-CV holds out one death and ten controls, so at least seven deaths and enough remaining controls are necessary. The boundary also requires variation in both age and rounded cosine. Check the data if a rounded cosine is constant, particularly when a large-scale measurement dominates the vector norm.
