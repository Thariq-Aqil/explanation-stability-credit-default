# explanation-stability-credit-default

**Stability of Global and Individual Explanations After Model Retraining in Credit Card Default Prediction**

Code, data, and outputs for the Group 4 paper, Supervised Machine Learning course,
Institut Teknologi Sepuluh Nopember (ITS). The manuscript is submitted separately and is not part of this repository.

## Overview

A lender that uses machine learning to flag risky customers is expected to state the main reasons for each decision.
Stability studies often report the agreement of global feature rankings across retrained models. That does not show
whether the main reasons stay the same. This study measures global and individual stability with the same measures and
on the same retrained models.

- Data: UCI *Default of Credit Card Clients* (30,000 rows; 29,965 after cleaning; 23 predictors; 22.12% default rate).
- Models: Logistic Regression (L2), L1-regularized Logistic Regression, Random Forest, XGBoost, XGB-1 (depth-one additive boosting), Explainable Boosting Machine (no interactions), MLP.
- Leakage-free protocol: deterministic cleaning, stratified 80/20 split with a locked test set, all preprocessing inside the Pipeline, test set used once.
- Retraining: 30 bootstrap samples on the primary split (seed 42) and 10 on each of four other splits (seeds 43 to 46).
- Individual reasons: for customers flagged by two retrained versions of a model, the share with the same first reason and with the same four reasons.
- Both levels: Kendall's W of the 23 ranks, and the share of model pairs with the same four leading predictors.
- Explanations are read as **associations within the model, not causal effects**.

## Repository contents

| File | Description |
|---|---|
| `default of credit card clients.xls` | Raw UCI data (30,000 rows, header on the second row) |
| `run_all.py` | Runs all scripts in `analysis/` in the right order |
| `analysis/` | Scripts, tables, and the figure for the stability of global and individual explanations; see [`analysis/README.md`](analysis/README.md) for the source of each number in the paper |
| `stabilitas_penjelasan_kelompok4_none.ipynb` | Main scenario: tuning, test performance (its output also shows the ROC-AUC confidence intervals of Table IV), first stability analysis, no imbalance handling |
| `stabilitas_penjelasan_kelompok4_class_weight.ipynb` | Sensitivity: class weighting (one split) |
| `stabilitas_penjelasan_kelompok4_smote.ipynb` | Sensitivity: SMOTE inside folds/bootstrap samples (one split) |
| `reports/` | Selected result tables and figures of the three notebooks; see [`reports/README.md`](reports/README.md) for their provenance and limitations |
| `requirements.txt` | Library versions |
| `hasil_run.pdf` | Summary of the notebook runs (in Indonesian), written before the analysis in `analysis/` |

Each notebook is self-contained. The three are identical except for the value of `IMBALANCE`.

## How to run

Run the steps in this order. All commands are run from the repository folder.

**1. Install Python 3.12 or 3.13 and the libraries.** The versions in `requirements.txt` are fixed, because other
versions can change the numbers or stop the code.

```bash
git clone https://github.com/Thariq-Aqil/explanation-stability-credit-default.git
cd explanation-stability-credit-default
pip install -r requirements.txt
```

**2. Check the data.** `default of credit card clients.xls` is already in the repository folder. No download is needed.

**3. Run the notebooks.** They tune the models and evaluate them on the test set. Open each one with
`jupyter notebook` and choose *Run all*, in this order. `QUICK = False` is already set, which is the full run.

| Order | Notebook | Used in the report | Time |
|---|---|---|---|
| 3a | `stabilitas_penjelasan_kelompok4_none.ipynb` | Table IV | about 40 minutes |
| 3b | `stabilitas_penjelasan_kelompok4_class_weight.ipynb` | Section IV-E, class weighting | about 40 minutes |
| 3c | `stabilitas_penjelasan_kelompok4_smote.ipynb` | Section IV-E, SMOTE | about 80 minutes |

The results are written to `reports/none/`, `reports/class_weight/`, and `reports/smote/`. The notebooks in this
repository already contain the output of the full run, so they can also be read without running them.

**4. Run the stability analysis.** One command runs all scripts in `analysis/` in the right order.

```bash
python run_all.py
```

| Order | Script | Used in the report |
|---|---|---|
| 4a | `stabilitas_alasan.py` | Retrains the models; needed by the steps below |
| 4b | `ringkas_alasan.py` | Table V, Table VI, Fig. 1 |
| 4c | `bandingkan_tingkat.py` | Table VIII |
| 4d | `contoh_nasabah.py` | Table VII |
| 4e | `analisis_tambahan.py`, `cek_ebm.py`, `cek_atribusi.py` | Supporting numbers in Section IV |
| 4f | `tanpa_sex_marriage.py` | Section IV-E, results without `SEX` and `MARRIAGE` |

The tables and the figure are written to `analysis/tabel/`. Retraining takes about two hours on two CPU cores. Finished
retrainings are saved, so an interrupted run continues with the same command. The test performance on the other four
splits is a separate and slow step: `python analysis/performa_split_lain.py 43 44 45 46`.

**5. Compare with the report.** After step 4, `git status` should list no changed `.csv` file in `analysis/tabel/`,
which means that the new tables are identical to the ones used in the report. The source of every number in the report
is listed in [`analysis/README.md`](analysis/README.md).

Table V comes from step 4, not from the notebooks. The notebooks contain an earlier stability analysis with fewer
observations, so their W values differ slightly; see [`reports/README.md`](reports/README.md).

**What was checked.** On 29 December 2026 the steps were tested on Linux with Python 3.13 and the versions in
`requirements.txt`:

- The tuning and test evaluation of the `none` notebook gave every number of Table IV again. Only the decision threshold of XGBoost differed slightly (0.269 instead of 0.280), with the same F1-score.
- Two retrainings of each of the seven models were repeated from the start and were identical to the saved ones.
- All tables in `analysis/tabel/` were rebuilt from the saved retrainings without any difference.
- The class weighting and SMOTE notebooks were not rerun. Their numbers come from the output saved in the notebooks.

On other operating systems the last decimals can differ slightly.

## Main results

Means over five splits. "Same top four" compares the four predictors with the largest absolute attribution. "Same four
reasons" compares the four attributions that raise the risk most, for customers flagged by both retrained models.

| Model | W, global | W, customer | Same top four, global | Same top four, customer | Same four reasons |
|---|---|---|---|---|---|
| Random Forest | 0.918 | 0.704 | 29.8% | 22.5% | 30.8% |
| EBM | 0.844 | 0.679 | 7.1% | 10.8% | 18.0% |
| XGBoost | 0.835 | 0.695 | 18.0% | 21.2% | 26.5% |
| XGB-1 | 0.758 | 0.746 | 23.8% | 20.0% | 25.4% |
| Logistic Regression | 0.745 | 0.767 | 24.1% | 20.3% | 25.8% |
| Logistic Regression (L1) | 0.740 | 0.761 | 24.2% | 20.6% | 26.0% |

- Test ROC-AUC ranges from 0.757 (logistic regression) to 0.776 (XGBoost) on the primary split.
- A high Kendall's W can hide changes in the leading predictors. Global W is 0.74 to 0.92, but the four leading predictors are identical in only 7% to 30% of model pairs.
- Only 18% to 31% of the customers flagged by both models receive the same four reasons.
- Customers flagged by all 30 retrained versions of a model receive a median of 7 to 12 different sets of four reasons.
- With the same measures, individual explanations are not consistently less stable than global explanations. W is clearly higher at the global level only for Random Forest, EBM, and XGBoost.
- Averaging ten retrained models raises the share of identical reasons to 55% to 71% on the primary split, without lowering ROC-AUC on the reference set.
- Permutation importance looks far less stable with 2 repeats on 1,500 observations (W 0.42 to 0.69) than with 10 repeats on all 3,596 reference observations (W 0.70 to 0.79).
- Grouping the 23 variables raises W, but random groups of the same sizes raise it by a similar amount. The gain is therefore not evidence that the real groups are more stable.
- Without `SEX` and `MARRIAGE`, the results are similar: global W is 0.74 to 0.90, and 18% to 31% of jointly flagged customers receive the same four reasons.
- Class weighting and SMOTE were run on one split only, for global rankings.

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
4. Bassa Bhaskara Desno Gabrihi
5. Naomy Athaya Jovany
6. Shafira Fajriyatul Hasanah
