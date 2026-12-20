# 2d_cnn_bar - 30x30 bar-chart 2D CNN: data, weights and results

The 2D CNN (traditional) branch: R2 = 0.889, MAE = 2.64, RMSE = 3.90
(Secs. 2.3.4-2.3.5, Tables 1/5, Figs. 4/10).

## Contents

| File | Purpose |
|---|---|
| `XRD.py` | build the 30x30 bar-chart images from the CIF files |
| `composition_vector.py` | composition-vector construction (Sec. 2.2) |
| `labels.csv`, `features.csv`, `composition_vectors.csv` | dataset files |
| `best_model.pth`, `model.pth` | stored weights |
| `test_predictions.csv`, `training_metrics.csv`, `training_history.pkl` | recorded results |

## Notes

- `images/` (518 30x30 images) is not stored; run `XRD.py` after unzipping `cif.zip`
  into this folder (see the top-level README).
- The training code of the 2D CNN models, the ablations and the Optuna tuning are not
  included in this release.
