# XRD-composition multimodal model for microwave dielectric constants

Code and data accompanying the manuscript

> **Enhanced Microwave Dielectric Constant Prediction via Multimodal Deep Learning
> Fusing XRD Patterns and Chemical Composition**
> *Modelling and Simulation in Materials Science and Engineering* (MSMSE-109317)

## Repository layout

| Path | Contents |
|---|---|
| `Supplementary_Data.xlsx` | Curated dataset. Three subsets matching the split used in the paper (seed 42): `Training` (354 rows), `Validation` (76) and `Test` (76), each with Sample_ID, Formula, Materials_Project_ID, Dielectric_constant and the cell parameters a, b, c (A), alpha, beta, gamma (deg), volume (A^3). `Composition`: 118 element fractions for all 506 entries (sum to 1). `XRD_simulation_parameters`: settings used to simulate the patterns. |
| `1d_fcn_bn/` | 1D FCN + batch-normalisation multimodal main model, ablations, baselines, robustness/Shapley/duplicate/cross-validation analyses |
| `2d_cnn_bar/` | 30x30 bar-chart 2D CNN (concat / gate / attention, ablations, Optuna tuning) |
| `2d_cnn_curve/` | 128x256 continuous-curve 2D CNN and the XRD pattern generator |
| `cgcnn/` | CGCNN baseline re-run on the identical 354/76/76 split |
| `predictions/` | Test-set predictions and per-epoch metrics for each fusion configuration |
| `logs/` | Original training logs |
| `cif.zip` | Materials Project CIF files used to simulate the XRD patterns |

Each folder has its own `README.md` with a file-by-file description and the
corresponding section/table/figure of the paper.

## Requirements

```bash
pip install -r requirements.txt
```

TensorFlow (Keras) for the 1D model, PyTorch for the 2D CNNs and CGCNN,
pymatgen for the XRD simulation.

## Getting the input data

The 8192-point simulated patterns and the 2D images are too large to store in
this repository. They are regenerated from the CIF files in about one minute:

```bash
# XRD patterns (8192 points) and 128x256 curve images -> xrd_outputs_8192/
cd 2d_cnn_curve
unzip ../cif.zip -d .
python generate_xrd.py

# the folders expected by the training scripts
mkdir -p csv images ../1d_fcn_bn/csv
cp xrd_outputs_8192/csv/*.csv csv/
cp xrd_outputs_8192/csv/*.csv ../1d_fcn_bn/csv/
cp xrd_outputs_8192/images/*.png images/

# 30x30 bar-chart images for the traditional 2D CNN
cd ../2d_cnn_bar
unzip ../cif.zip -d .
python XRD.py
mkdir -p images
cp xrd_outputs/*.png images/
```

## Reproducing the paper

All scripts use relative paths and run from their own folder.

```bash
cd 1d_fcn_bn && python train_1d_fcn_bn.py      # main model, 354/76/76, seed 42
python train_1d_fcn_bn_cv.py                    # five-fold cross-validation
python baseline_lee_fcn_mlp.py                  # Lee-style FCN-MLP baseline
python exp_robustness.py                        # instrumental perturbations
python exp_noise.py                             # Poisson counting statistics
python exp_shapley.py                           # two-modality Shapley decomposition
python exp_duplicate_groups.py                  # duplicate-composition audit
python exp_cv_grouped.py                        # random vs grouped CV

cd ../2d_cnn_bar && python train_2d_bar_cnn.py
cd ../2d_cnn_curve && python train_2d_curve_cnn.py

cd ../cgcnn && python train_cgcnn_matched.py    # see cgcnn/README.md for the official CGCNN code
```

`best_model.weights.h5` (1D main model) and `best_model.pth` (2D models) are the
checkpoints reported in the paper; loading them reproduces the stored test-set
predictions (`test_predictions.csv`).

## Data provenance

Crystal structures were retrieved from the **Materials Project**
(https://next-gen.materialsproject.org, CC BY 4.0; Jain A *et al* 2013
*APL Mater.* **1** 011002, doi:10.1063/1.4812323). Dielectric constants are
literature-reported values compiled for this study. XRD patterns are simulated
with pymatgen (Cu K-alpha, 2theta 5-86.91 deg, 8192 points, Gaussian FWHM
0.15 deg, random sixth-order polynomial background at 5% of the maximum
intensity).
