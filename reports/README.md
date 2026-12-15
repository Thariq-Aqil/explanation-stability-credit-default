# reports

Result tables and figures for the three imbalance scenarios (`none`, `class_weight`, `smote`).
Each subfolder holds the outputs shown in the executed notebooks (B = 30 bootstrap retrainings, seed 42).

| File | Content |
|---|---|
| `test_metrics.csv` | Test metrics per model at the F1 threshold |
| `test_pairwise_vs_lr.csv` | AUC difference versus logistic regression, with confidence interval and McNemar p |
| `stability_table.csv` | Explanation stability (Kendall's W, Spearman, Jaccard, group-level W, local cosine) |
| `paired_method_tests.csv` | Paired comparison of explanation methods (descriptive) |
| `rank_by_method_head12.csv` | Top 12 variables by rank in each model and method |
| `direction_agreement.csv` | Agreement on effect direction across models |
| `bill_group_stability.csv` | Stability within the correlated BILL_AMT group |
| `sanity_pay0.csv` | Domain sanity check of the PAY_0 effect |
| `stability_bars.png`, `agreement_heatmap.png` | Figures |

Note: these files were extracted from the output cells of the executed notebooks. Running a notebook
regenerates the complete set, including files not listed here (`test_metrics_by_threshold.csv`,
`test_metrics_ci.csv`, `stability_by_kind.csv`, `agreement_spearman.csv`, the full `rank_by_method.csv`)
and the intermediate checkpoints (`*.pkl`).
