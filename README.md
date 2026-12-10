# Cancer subtype classification from gene expression

[![ci](https://github.com/SunnyKK007/gene-expression-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/SunnyKK007/gene-expression-ml/actions/workflows/ci.yml)

Classifies tumour types and subtypes from microarray gene expression on four public cancer datasets, with an evaluation protocol built to avoid the usual mistakes in small-sample omics ML: label errors, data leakage, and single-split accuracy numbers.

**Research code only. Not for diagnosis.**

## Headline results

Balanced accuracy, mean ± SD over 5 repeats of 5-fold nested cross-validation, folds grouped by patient. Chance is the score of always predicting the most common class.

| Dataset (GEO) | Task | Samples | Logistic regression | Best other model | Chance |
|---|---|---|---|---|---|
| Brain (GSE50161) | 5 tumour types | 130 | **0.967 ± 0.008** | Linear SVM 0.955 | 0.20 |
| Leukaemia (GSE28497) | 8 ALL subtypes | 281 | **0.833 ± 0.012** | Linear SVM 0.824 | 0.125 |
| Breast (GSE45827) | 6 subtypes | 151 | **0.967 ± 0.011** | Random forest 0.959 | 0.17 |
| Renal (GSE53757) | ccRCC vs normal | 141 | 0.986 ± 0.000 | **Random forest 0.993** | 0.50 |

- **External validation.** The renal model, trained on GSE53757 and applied unchanged to a different study (GSE66270, 28 samples, different patients and lab), classified 28 of 28 correctly (ROC AUC 1.0), with and without per-study normalisation.
- **Simple models hold up.** Logistic regression matches or beats random forest and gradient boosting on all four datasets. After a corrected resampled t-test with Holm adjustment, the only significant gap is logistic regression over random forest on leukaemia (+0.073, p = 0.033).

Full tables, confusion matrices, calibration and gene lists: [`results/RESULTS.md`](results/RESULTS.md).

## What makes this more than a benchmark

### 1. Label audit against the original GEO records
The datasets come from [CuMiDa](https://sbcb.inf.ufrgs.br/cumida), a curated collection. Checking its labels against the original GEO sample sheets found problems:

- **Renal GSE53757:** CuMiDa dropped one array and shifted the tumour/normal labels of the next 16 samples by one position. One more tumour/normal pair contradicts known kidney and tumour markers and is excluded.
- **Leukaemia GSE28497:** CuMiDa merges the 16 Ph+ (BCR-ABL1) cases into a catch-all class and disagrees with GEO on 3 more samples. The GEO subtypes are used instead (19 labels changed).

To test whether a model could find such errors on its own, it was trained on the original CuMiDa labels and flagged samples whose out-of-fold probability for their stated label was below 0.2. On renal, all 12 flagged samples were real errors confirmed by GEO (12 of the 18 corrections). On leukaemia the same method found only 2 of 19, because those are subtype definition differences, not swapped labels.

### 2. A demonstration of feature-selection leakage
Selecting genes on the full dataset before cross-validation is a common mistake. With shuffled (meaningless) labels, the leaky protocol scores well above chance while the correct protocol does not:

| Dataset | Chance | Shuffled labels, correct | Shuffled labels, leaky |
|---|---|---|---|
| Brain | 0.20 | 0.19 | 0.33 |
| Leukaemia | 0.125 | 0.12 | 0.21 |
| Breast | 0.17 | 0.16 | 0.34 |
| Renal | 0.50 | 0.50 | 0.64 |

![leakage](results/figures/leakage.png)

### 3. Stable gene signatures
Stability selection (100 patient-grouped subsamples) recovers known biology. Renal: hypoxia and glycolysis genes CA9, EGLN3, PDK1, HK2, SLC16A3, NDUFA4L2. Breast: ESR1, ERBB2 and proliferation genes. Leukaemia: PAX5, CD19, CD3E, LCK, PBX1. 13 of the 50 PAM50 breast-subtype genes (including ESR1, ERBB2, MLPH, MELK, CENPF) appear in the 49-gene breast signature.

## Method

```
expression matrix -> top-2000 variance probes -> standardise -> top-k ANOVA genes -> classifier
                     (every step fitted on training folds only, inside the pipeline)
```

- **Nested CV:** 5-fold outer loop for evaluation, 3-fold inner grid search over k in {50, 200, 1000} and regularisation, repeated 5 times with different seeds.
- **Patient grouping:** StratifiedGroupKFold keeps a patient's tumour and normal samples on the same side of every split.
- **Models:** logistic regression (pre-specified reference), linear SVM, random forest, histogram gradient boosting, k-NN and a majority-class baseline. All are class-balanced where the model supports it.
- **Statistics:**
  - Balanced accuracy, macro-F1, one-vs-rest ROC AUC, Brier score and calibration curves.
  - Bootstrap 95% confidence intervals.
  - Nadeau-Bengio corrected resampled t-test with Holm adjustment for model comparisons.
- **Reproducibility:**
  - Pinned config in `configs/default.toml`.
  - SHA-256 checks on all data files.
  - `results/run.json` records the git commit, package versions and data hashes of the run.

## Run it

Requires Python 3.11 or later.

```bash
pip install -e ".[dev]"
gexml all          # download, prepare, benchmark, leakage, audit, signature, external, report (~15 min on a laptop)
pytest -q          # 22 tests
```

The processed data (`data/processed/*.parquet`) and verified labels (`data/labels/`) are committed, so `gexml benchmark` and the later steps run without downloading the raw files.

Train and save a model, then predict on new samples (a CSV with probes as columns):

```bash
gexml train --datasets Renal_GSE53757 --model logreg
gexml predict models/Renal_GSE53757-logreg-<hash>.joblib samples.csv -o predictions.csv
```

## Layout

```
src/gexml/   data.py (download, checksums)   labels.py (GEO label rebuild)   pipeline.py (models)
             evaluate.py (nested CV)   stats.py (metrics, tests)   leakage.py   audit.py
             signature.py   external.py   model_io.py   report.py   cli.py
data/        processed matrices, GEO sample sheets, verified labels, manifest
results/     benchmark outputs, RESULTS.md, figures
tests/       unit tests, including the label corrections
```

## Limitations

- Microarray data from single studies. Only the renal model is tested on an external cohort, and that cohort is small (28 samples).
- Breast "cell_line" and normal brain classes partly reflect tissue composition, not tumour biology alone.
- Signature genes are those that differ between classes, not a minimal or causal set.

## Data and licence

Data from NCBI GEO via CuMiDa (Feltes et al., 2019, *J Comput Biol*). Code under the MIT licence.
