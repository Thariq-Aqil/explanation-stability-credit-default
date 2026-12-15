# reports

Selected result tables and figures for the three imbalance scenarios (`none`, `class_weight`, `smote`).
The scenario folders mirror the notebook output structure.

## Provenance and limitations

These committed files were recovered from the output cells of the executed notebooks, rather than copied from the original full-run output directory. CSV values reflect the precision displayed in the notebooks and may be rounded. Treat them as a convenient record of the displayed results, not as the original raw export files. The notebooks used seed 42 and report B = 30 bootstrap retrainings for these outputs.

The repository does not include the original intermediate `.pkl` checkpoints. Re-running a notebook writes a fresh complete set of outputs to its scenario folder; those files may differ slightly with library versions, as noted in the top-level README.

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

Running a notebook regenerates the complete set, including files not listed here
(`test_metrics_by_threshold.csv`, `test_metrics_ci.csv`, `stability_by_kind.csv`,
`agreement_spearman.csv`, the full `rank_by_method.csv`) and intermediate checkpoints (`*.pkl`).
