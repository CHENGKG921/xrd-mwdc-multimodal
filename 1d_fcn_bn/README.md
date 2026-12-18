# 1d_fcn_bn - 1D FCN multimodal main model

Directory of the main model: 12 Conv1D layers (with BN) + 7 MLP layers, concat fusion.
Test set R2 = 0.887, MAE = 2.19, RMSE = 3.94.

## Code

| File | Purpose | Paper location |
|---|---|---|
| `train_1d_fcn_bn.py` | main model | Secs. 2.3.2, 2.3.3 |
| `train_1d_fcn_bn_cv.py` | five-fold cross-validation | Table 2, Fig. 5 |
| `ablation_1d_strideconv.py` | ablation: MaxPool -> strided convolution | Table 6 |
| `ablation_1d_residual.py` | residual second-order correction experiment | Sec. 3.2 |
| `baseline_lee_fcn_mlp.py` | Lee-style FCN-MLP baseline reproduction | Table 7 |
| `baseline_random_forest.py` | random forest baseline | Table 7 |
| `exp_robustness.py` | sensitivity analysis to instrumental perturbations | Sec. 3.6, Table S4 |
| `exp_noise.py` | Poisson counting-statistics test | Sec. 3.6, Table S4 |
| `exp_shapley.py` | two-modality Shapley/LMG decomposition | Sec. 3.3.2, Table S7 |
| `exp_duplicate_groups.py` | duplicate-composition audit and decontaminated retraining | Sec. 3.1, Tables S5/S6 |
| `exp_cv_grouped.py` | random vs grouped cross-validation | Sec. 3.1, Table S6 |
| `exp_1d_cnn_pytorch.py`, `exp_1d_cnn_pytorch_mlp16.py` | PyTorch reference implementation of the 1D branch | - |
| `check_data.py` | data integrity check | - |

## Data

- `labels.csv`: 506 dielectric-constant labels
- `features.csv`: chemical formula + 118 element fractions
- `csv/`: 518 simulated XRD patterns (covering the 506 samples, 8192 points each)

## Training outputs

- Weights: `best_model.weights.h5` (main model), `best_model_1d_fcn.pth`, `best_model_lee.weights.h5`,
  `best_model_multimodal_64_16.pth`, `best_model_multimodal_custom.pth`, `model_a_adapted.keras`
- Predictions and metrics: `test_predictions*.csv`, `training_metrics*.csv`, `training_history*.pkl`
- Figures: generated automatically when the scripts run (`predictions*.png`, `training_curves*.png`, `cv_boxplot.png`, etc.) and not stored in this directory
- Supplementary-analysis results: `exp_shapley_summary.csv`, `exp_robustness_final.csv`, `exp_noise_results.csv`,
  `exp_composition_*.csv`, `exp_cv_*.csv`
