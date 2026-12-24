# analysis

Scripts, tables, and the figure for the main questions of the paper: when a model is retrained on a new bootstrap
sample, does a customer who is still flagged as high risk receive the same reasons, and does this differ from the
global ranking under the same measures?

Code comments and column names are in Indonesian, like the notebooks. The column names are translated below.

## How to run

Run from any folder, after `pip install -r requirements.txt`. The scripts read
`default of credit card clients.xls` from the repository root.

```bash
python analysis/stabilitas_alasan.py 42                 # primary split, 30 retrainings
B=10 python analysis/stabilitas_alasan.py 43 44 45 46   # four other splits, 10 retrainings each
python analysis/ringkas_alasan.py                       # tables and Fig. 1
python analysis/bandingkan_tingkat.py                   # both levels with the same measures
python analysis/analisis_tambahan.py                    # supporting numbers
python analysis/cek_ebm.py                              # EBM with the default number of outer bags
python analysis/cek_atribusi.py                         # additive attributions versus SHAP
python analysis/performa_split_lain.py 43 44 45 46      # test performance on the other splits
```

`B=10 python ...` is Linux and macOS syntax. In Windows PowerShell use `$env:B=10; python ...`.

The two `stabilitas_alasan.py` commands took about 80 minutes in total on two CPU cores. Each retraining is saved
to `analysis/hasil/`, so an interrupted run continues where it stopped. That folder is about 60 MB and is not
committed. `performa_split_lain.py` repeats the tuning for every split and is slow as well.

## Scripts

| Script | What it does |
|---|---|
| `stabilitas_alasan.py` | Retrains each model on bootstrap samples; saves scores, local attributions, and permutation importance |
| `ringkas_alasan.py` | Computes Kendall's W, the agreement of individual reasons, the random grouping baseline, and the averaging experiment |
| `bandingkan_tingkat.py` | Computes Kendall's W and the share of identical top-four sets at the global and customer level, and the random baseline for grouped reasons |
| `analisis_tambahan.py` | Additivity check, near-ties, share of `PAY_0`, agreement between different models, ROC-AUC of averaged models |
| `cek_ebm.py` | Repeats eight EBM retrainings with the library default for `outer_bags` |
| `cek_atribusi.py` | Compares additive attributions with SHAP values for XGB-1 and logistic regression |
| `performa_split_lain.py` | Runs the code of the `none` notebook with another split seed, up to the test evaluation |

## Where the numbers in the paper come from

| In the paper | File |
|---|---|
| Table V, test performance on split 42 | `reports/none/test_metrics.csv`, `reports/none/test_pairwise_vs_lr.csv` |
| Test performance on five splits | `tabel/performa_lima_split.csv` |
| Table VI, column "Attribution" | `tabel/alasan_per_split.csv` (split 42, column `W`) |
| Table VI, permutation importance (PFI) columns | `tabel/pfi.csv` |
| Random grouping baseline | `tabel/kelompok_acak.csv` |
| Table VII | `tabel/alasan_per_split.csv` |
| Table VIII, both levels with the same measures | `tabel/dua_tingkat.csv` |
| Reasons mapped to the five feature groups | `tabel/alasan_kelompok_acak.csv` |
| Near-ties, share of `PAY_0`, additivity | `tabel/pemeriksaan_model.csv` |
| Agreement between different models | `tabel/antar_model.csv` |
| Fig. 1, averaging over K retrained models | `tabel/rata_rata_model.csv`, `tabel/auc_rata_rata.csv` |
| EBM with 14 outer bags | `tabel/cek_ebm.csv` |
| Additive attributions versus SHAP | `tabel/cek_atribusi.csv` |
| Class weighting and SMOTE | `reports/class_weight/`, `reports/smote/`, compared with `reports/none/` |

`performa_lima_split.csv` was copied from the group's notes of the run on 27 November 2026, rounded to three
decimals. The raw files of splits 43 to 46 from that run are not in this repository.
`performa_split_lain.py` repeats the calculation.

## Column names

| Column | Meaning |
|---|---|
| `W` | Kendall's W of the global importance ranking of the 23 predictors |
| `n_berisiko` | Mean number of flagged customers among the 1,500 reference observations |
| `keputusan_berubah` | Share of customers whose flag differs between two retrained models |
| `alasan1_sama` | Share of commonly flagged customers with the same first reason |
| `top1_identik` to `top4_identik` | Share of commonly flagged customers with an identical set of one to four reasons |
| `top4_jaccard` | Mean Jaccard index of the two sets of four reasons |
| `top4_kelompok_identik` | Same feature groups among the four reasons |
| `kelompok_top2_identik` | Identical top two reasons when attributions are first summed within the five feature groups |
| `W_5_asli`, `W_5_acak_median` | W for the five real feature groups, and the median over 500 random groupings of the same sizes |
| `proporsi_acak>=asli` | Share of random groupings whose W is at least as high as that of the real groups |
| `W_global`, `W_nasabah` | Kendall's W of the global ranking, and the mean W of the rankings of single customers |
| `empat_global`, `empat_nasabah` | Share of model pairs with an identical set of the four largest absolute attributions |
| `asli`, `acak_median` | Identical feature groups among the four reasons, for the real groups and the median of 200 random groupings |
| `W_lama_2x1500` | W of PFI with 2 repeats on 1,500 observations |
| `W_baru_10x3596` | W of PFI with 10 repeats on all 3,596 reference observations |
| `W_model_tetap_2x1500` | W of PFI with the model held fixed, so only the permutations change |
| `identik_jarak_sepertiga_bawah`, `identik_jarak_sepertiga_atas` | Identical reasons for customers in the lowest and highest third of the gap between the fourth and fifth attribution |

Model codes: `lr` logistic regression (L2), `lr_l1` logistic regression (L1), `rf` random forest, `xgb` XGBoost,
`xgb1` depth-one XGBoost, `ebm` explainable boosting machine without interactions, `mlp` multilayer perceptron.

## Versions

Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, shap 0.54.1, interpret 0.7.8,
xgboost 3.5.0, matplotlib 3.11.2. The performance run on splits 43 to 46 used xgboost 3.4.1.
Results may differ slightly with other versions.
