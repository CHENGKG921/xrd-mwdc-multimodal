# 2d_cnn_curve - 128x256 continuous-curve 2D CNN

The "new 2D representation" discussed in Secs. 2.3.5 and 3.5: R2 = 0.795.

## Contents

| File | Purpose |
|---|---|
| `generate_xrd.py` | generate the 8192-point XRD patterns and the 128x256 continuous-curve images from the CIF files |
| `labels.csv`, `features.csv` | dataset files |
| `best_model.pth`, `model.pth`, `training_history.pkl` | stored weights and training history |

## Notes

- `CIF/`, `csv/` and `images/` are not stored; see the top-level README for how to
  regenerate them from `cif.zip`.
- The training code of the 2D curve model is not included in this release.
