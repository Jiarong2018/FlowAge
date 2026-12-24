# FlowAge

FlowAge characterizes how an individual's physiological measurements change between two assessments. It evaluates whether angular similarity (cos θ) between successive phenotypic states, interpreted in the context of chronological age, predicts subsequent all-cause mortality.

This repository implements five UK Biobank (UKB) analyses in Python. They start from prepared, paired assessments. The demonstration uses synthetic observations and requires no cohort access.

## Quick start

Use **Python 3.12**. From the repository root on macOS or Linux, run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
flowage demo --out results/demo
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. The last two commands are the same.

The installer reads [requirements.txt](requirements.txt). For a complete version snapshot of the tested Linux environment, install `python -m pip install -r requirements-lock.txt` before installing the package. To run directly from the source directory, install `python -m pip install -r requirements.txt` and use `python -m flowage` in place of `flowage`.

**Check the demo.** Each synthetic pair has 160 rows, 16 phenotypes and 16 simulated events. Open `results/demo/02/main/summary.csv` for performance across splits and `results/demo/02/main/diagnostics.pdf` for a single split. The LOCO output contains 48 rows per pair, one for each of three models in each of 16 folds. The benchmark reports the two pairs separately. These values verify the workflow only.

## Run the analyses

Prepare one CSV per visit pair following the [input specification](docs/input.md). Use a new or empty output directory for each run. The complete workflow requires 16 phenotypes per visit and fits the two subcohorts separately.

```bash
flowage all --pair02 data/pair02.csv --pair12 data/pair12.csv --out results/ukb
```

Each analysis can also run independently. The examples use the synthetic files produced by the demo.

```bash
flowage main --input results/demo/synthetic/pair02.csv --out results/main
flowage loco --input results/demo/synthetic/pair02.csv --out results/loco
flowage boundary --input results/demo/synthetic/pair02.csv --out results/boundary
flowage contributions --input results/demo/synthetic/pair02.csv --pair 02 --out results/ranks
flowage km --pair02 results/demo/synthetic/pair02.csv --pair12 results/demo/synthetic/pair12.csv --out results/km
```

| Command | Python module | Main outputs |
| --- | --- | --- |
| `main` | [ukb_main.py](flowage/ukb_main.py) | 100 stratified splits, summary, seed-42 confusion matrix, ROC and precision–recall curves |
| `loco` | [loco_cv.py](flowage/loco_cv.py) | Fold metrics and summaries for age with each available longitudinal feature |
| `boundary` | [decision_boundary.py](flowage/decision_boundary.py) | Mean quadratic score surface, contour coordinates and figure |
| `contributions` | [phenotype_contributions.py](flowage/phenotype_contributions.py) | Rank counts by outcome and heatmaps |
| `km` | [km_benchmark.py](flowage/km_benchmark.py) | Age-indexed curves, 1,000 random classifications per pair and recall summaries |
| `features` | [data.py](flowage/data.py) | Optional participant-level feature export with age and outcome |

The full run groups outputs under `02/`, `12/` and `km/`. Individual commands write directly to their output directory. Figures are saved as PDF and PNG. Each successful command writes `run.json` with software versions and settings. Use `flowage --help` or `flowage boundary --help` for options.

## Interpretation and reproducibility

- The main model uses age and cos θ. LOCO-CV also evaluates the transition vector and its magnitude separately with age. The quadratic boundary is a separate visualization model.
- The source analyses standardize predictors on the full sample before splitting. They also use test labels to adjust decision thresholds. Treat adjusted metrics as descriptive. Fields containing `_at_05` use a fixed threshold of 0.5 and retain the same full-sample scaling.
- The age-indexed Kaplan–Meier benchmark uses assessment age as its duration. It provides a random classification reference. A conventional survival analysis would require event or censoring times.
- [Analysis details](docs/methods.md) describe precision, seeds, sampling, thresholds, output fields and the benchmark replay option.

## Data access and privacy

UK Biobank participant data are excluded. Researchers can [apply for UK Biobank access](https://www.ukbiobank.ac.uk/enable-your-research/apply-for-access). The associated study used UK Biobank Application No. 99539. Cohort selection, visit linkage and three-year landmark eligibility must be established upstream.

Keep restricted inputs and derived results in an approved environment. The repository ignores local `data/` and `results/` directories. Review outputs before sharing, including small cell counts and fold-level results. The CLI exports individual features only with `features`, individual contributions and ranks only with `--individual`, and participant points on the boundary only with `--show-points`.

## Tests

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs the tests and a short synthetic workflow on Python 3.12. The tests require no Jupyter installation or private inputs.
