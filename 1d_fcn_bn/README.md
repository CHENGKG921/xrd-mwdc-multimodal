# 1d_fcn_bn - 1D FCN multimodal model: data, weights and baselines

Recorded results of the 1D multimodal model: test set R2 = 0.887, MAE = 2.19, RMSE = 3.94
(Secs. 2.3.2-2.3.3, Table 1, Figs. 3/5/6/7/8/9).

## Contents

| File | Purpose | Paper location |
|---|---|---|
| `labels.csv` | 506 dielectric-constant labels | - |
| `features.csv` | chemical formula + 118 element fractions | - |
| `best_model.weights.h5` | stored weights of the 1D multimodal model | Table 1 |
| `test_predictions.csv`, `training_metrics.csv` | recorded test-set predictions and per-epoch metrics | Table 1 |
| `test_predictions_lee.csv`, `test_predictions_multimodal_64_16.csv`, `training_metrics_multimodal_64_16.csv` | recorded baseline / variant outputs | Table 7 |
| `exp_shapley_summary.csv` | recorded two-modality Shapley/LMG results | Sec. 3.3.2, Table S7 |
| `exp_robustness_final.csv`, `exp_noise_results.csv` | recorded perturbation and counting-statistics results | Sec. 3.6, Table S4 |
| `exp_composition_*.csv`, `exp_cv_*.csv` | recorded duplicate-composition and cross-validation results | Sec. 3.1, Tables S5/S6 |
| `baseline_lee_fcn_mlp.py` | Lee-style FCN-MLP baseline reproduction | Table 7 |
| `baseline_random_forest.py` | random forest baseline | Table 7 |
| `check_data.py` | data integrity check | - |

## Notes

- The training code of the proposed 1D model, the ablations and the analysis scripts is
  not included in this release.
- `csv/` (518 simulated XRD patterns) is not stored; see the top-level README for how to
  regenerate it from `cif.zip`.
