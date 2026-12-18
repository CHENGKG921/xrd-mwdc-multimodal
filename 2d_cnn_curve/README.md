# 2d_cnn_curve - 128x256 continuous-curve 2D CNN

The "new 2D representation" discussed in Secs. 2.3.5 and 3.5: R2 = 0.795, lower than the 30x30 bar-chart version.

## Code

- `train_2d_curve_cnn.py`: main implementation
- `generate_xrd.py`: generate the 128x256 continuous-curve images from the CIF files (Gaussian broadening + sixth-order polynomial background)

## Data

- `CIF/`: 521 crystal structure files
- `csv/`: 518 simulated 1D patterns
- `images/`: 518 continuous-curve images of 128x256
- `labels.csv`, `features.csv`

## Training outputs

`best_model.pth`, `model.pth`, `training_history.pkl`

Figures are generated automatically when the scripts run (`predictions.png`, `training_curves.png`) and are not stored in this directory.
