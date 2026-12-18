# 2d_cnn_bar - 30x30 bar-chart 2D CNN

The 2D CNN (traditional) branch in the paper: R2 = 0.889, MAE = 2.64, RMSE = 3.90.

## Code

| File | Purpose | Paper location |
|---|---|---|
| `train_2d_bar_cnn.py` | main implementation supporting concat / gate / attention fusion | Secs. 2.3.4, 2.3.5, Tables 1/5 |
| `ablation_2d_no_bn.py` | ablation: remove BN | Table 3 |
| `ablation_2d_se_attention.py` | ablation: SE channel attention | Table 6 |
| `ablation_2d_no_rotation.py` | ablation: remove random-rotation augmentation | Table 6 |
| `train_2d_bar_cnn_cv.py` | five-fold cross-validation | Table 2, Fig. 5 |
| `tune_2d_optuna.py` | Optuna hyperparameter search | Sec. 2.4 |
| `composition_vector.py`, `XRD.py`, `Eg.py` | composition-vector construction, XRD imaging and helper scripts | Sec. 2.2 |

## Data

- `images/`: 518 grayscale bar-chart images of 30x30 (each pixel spans about 2.7 degrees of 2theta)
- `CIF/`: crystal structure files
- `labels.csv`, `features.csv`, `composition_vectors.csv`

## Training outputs

`best_model.pth`, `model.pth`, `test_predictions.csv`, `training_metrics.csv`, 
`training_history.pkl`

Figures are generated automatically when the scripts run (`attention_weights.png`, `predictions.png`, `training_curves.png`) and are not stored in this directory.
