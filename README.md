# XRD-composition multimodal model for microwave dielectric constants

Code and data accompanying the manuscript

> **Enhanced Microwave Dielectric Constant Prediction via Multimodal Deep Learning
> Fusing XRD Patterns and Chemical Composition**
> *Modelling and Simulation in Materials Science and Engineering* (MSMSE-109317)

## Repository layout

| Path | Contents |
|---|---|
| `Supplementary_Data.xlsx` | Curated dataset. Three subsets matching the split used in the paper (seed 42): `Training` (354 rows), `Validation` (76) and `Test` (76), each with Sample_ID, Formula, Materials_Project_ID, Dielectric_constant, the source DOI of the dielectric constant (Reference_DOI) and the cell parameters a, b, c (A), alpha, beta, gamma (deg), volume (A^3). `Composition`: 118 element fractions for all 506 entries (sum to 1). `XRD_simulation_parameters`: settings used to simulate the patterns. |
| `1d_fcn_bn/` | Dataset files, stored weights, recorded results and literature baseline scripts for the 1D multimodal study |
| `2d_cnn_bar/` | Scripts for the 30x30 bar-chart images and composition vectors, stored weights and recorded results |
| `2d_cnn_curve/` | XRD pattern generator (8192-point patterns and 128x256 continuous-curve images), stored weights and recorded results |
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

TensorFlow (Keras) for the Lee-style baseline, PyTorch for the CGCNN baseline,
pymatgen for the XRD simulation.

## Getting the input data

The 8192-point simulated patterns and the 2D images are too large to store in
this repository. They are regenerated from the CIF files in about one minute:

```bash
# XRD patterns (8192 points) and 128x256 curve images -> xrd_outputs_8192/
cd 2d_cnn_curve
unzip ../cif.zip -d .
python generate_xrd.py

# the folders expected by the scripts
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

## What is included

This repository provides the curated dataset, the scripts used to generate the
input data, the stored model weights, the recorded predictions and training logs,
and the reproduction scripts for the literature baselines. The training code of
the proposed models is not included in this release.

Stored weights: `1d_fcn_bn/best_model.weights.h5` (1D multimodal model) and the
`best_model.pth` files in `2d_cnn_bar/`, `2d_cnn_curve/` and
`predictions/best_2d_concat/`.

## Data provenance

Crystal structures were retrieved from the **Materials Project**
(https://next-gen.materialsproject.org, CC BY 4.0; Jain A *et al* 2013
*APL Mater.* **1** 011002, doi:10.1063/1.4812323). Dielectric constants are
literature-reported values compiled for this study. XRD patterns are simulated
with pymatgen (Cu K-alpha, 2theta 5-86.91 deg, 8192 points, Gaussian FWHM
0.15 deg, random sixth-order polynomial background at 5% of the maximum
intensity).
