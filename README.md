# explanation-stability-credit-default

**Stability of Intrinsic and Post-Hoc Explanations in Credit Card Default Prediction Under Bootstrap Retraining**

Code, data, and outputs for the Group 4 paper, Supervised Machine Learning course,
Institut Teknologi Sepuluh Nopember (ITS). The manuscript is submitted separately and is not part of this repository.

## Overview

Credit card default models are usually judged by accuracy, yet a credit analyst also needs the explanation of a
prediction to stay consistent when the model is retrained on slightly different data. This study compares the
**stability of intrinsic explanations** (logistic regression coefficients, additive effects of a depth-one XGBoost,
EBM terms) with **post-hoc explanations** (SHAP, permutation importance) across seven models.

- Data: UCI *Default of Credit Card Clients* (30,000 rows; 29,965 after cleaning; 23 predictors; 22.12% default rate).
- Models: Logistic Regression (L2), L1-regularized Logistic Regression, Random Forest, XGBoost, XGB-1 (depth-one additive boosting), Explainable Boosting Machine (no interactions), MLP.
- Leakage-free protocol: deterministic cleaning, stratified 80/20 split with a locked test set, all preprocessing inside the Pipeline, test set used once.
- Stability: bootstrap retraining (B = 30), measured with Kendall's W, pairwise Spearman correlation, top-k overlap (Jaccard), and cosine similarity of local attributions.
- Explanations are read as **associations within the model, not causal effects**.

## Repository contents

| File | Description |
|---|---|
| `default of credit card clients.xls` | Raw UCI data (30,000 rows, header on the second row) |
| `stabilitas_penjelasan_kelompok4_none.ipynb` | Main scenario: no imbalance handling |
| `stabilitas_penjelasan_kelompok4_class_weight.ipynb` | Sensitivity: class weighting (one split) |
| `stabilitas_penjelasan_kelompok4_smote.ipynb` | Sensitivity: SMOTE inside folds/bootstrap samples (one split) |
| `reports/` | Selected result tables and figures for all three scenarios; see [`reports/README.md`](reports/README.md) for their provenance and limitations |
| `hasil_run.pdf` | Summary of the full run of all three scenarios |

Each notebook is self-contained. The three are identical except for the value of `IMBALANCE`.

## How to run

1. Install Python 3.10 or newer, then install the libraries with `pip install -r requirements.txt`. The first notebook cell also installs `interpret`, `shap`, `xgboost`, `imbalanced-learn`, `xlrd`, and `openpyxl` if they are missing.
2. Put `default of credit card clients.xls` in the same folder as the notebook (in Google Colab: upload it through the *Files* panel).
3. Open one of the notebooks. In the configuration cell:
   - `QUICK = True` for a fast check (subsample, a few minutes); this is **not** a final result;
   - `QUICK = False` for the full run (`B_BOOT = 30`), which takes a long time.
4. Choose *Run all*. Results are written to `reports/<scenario>/` (CSV, PNG). The stability table is saved per model, so an interrupted run can be resumed. The selected files already committed under `reports/` were recovered from notebook outputs; see [`reports/README.md`](reports/README.md) before treating them as raw run artifacts.

From a terminal, settings can also be passed as environment variables: `IMBALANCE` (`none`, `class_weight`, `smote`), `QUICK`, `DATA_PATH`, `OUT_DIR`, `B_BOOT`.

The seed is fixed at `42`. Results may differ slightly with different library versions.

## Main results (scenario `none`, seed 42)

- Test ROC-AUC ranges from 0.758 to 0.776 (highest: XGBoost 0.776; XGB-1 and EBM 0.770).
- Most stable explanations (Kendall's W): SHAP on Random Forest 0.906; EBM (intrinsic) 0.838; SHAP on XGBoost 0.816; LR coefficients 0.775; XGB-1 0.768.
- Permutation importance is the least stable: W from 0.457 to 0.696.
- The variable `PAY_0` ranks first in every model and method combination.
- Stability is higher when the 23 variables are grouped into five feature groups (13 of 13 combinations); this is an association, not a cause.
- The `class_weight` and `SMOTE` scenarios were run on one split only.

The summary is in `hasil_run.pdf`. The committed `reports/` folder contains selected tables and figures; running a notebook produces the complete set of output files.

## Data source

I.-C. Yeh and C.-H. Lien, "The comparisons of data mining techniques for the predictive accuracy of
probability of default of credit card clients," *Expert Systems with Applications*, vol. 36, no. 2,
pp. 2473-2480, 2009. Dataset: UCI Machine Learning Repository, *Default of Credit Card Clients*
(see the UCI page for terms of use).

## Authors

Group 4, Supervised Machine Learning, ITS:

1. Muhammad Razan Thariq Aqil
2. Agata Corinna Aulia Widyawati
3. Muhammad Kafanal Kafi
4. Bassa Baskara Desno Gabrihi
5. Naomy Athaya Jovany
6. Shafira Fajriyatul Hasanah
