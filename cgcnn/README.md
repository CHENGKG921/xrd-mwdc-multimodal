# cgcnn - crystal-graph baseline

> The official CGCNN code is **not bundled** in this repository. Clone
> https://github.com/txie-93/cgcnn and place it here as `cgcnn-master_old/`;
> its `data/mydata/` must hold the CIF files, `atom_init.json` and `id_prop.csv`
> (all three are provided in `cif.zip` at the repository root).
`train_cgcnn_matched.py`: rerun entry point using **exactly the same 354/76/76 split** (seed 42) as the main model.

## Results (Table 7 of the paper)

| Run | Split | R2 | MAE | RMSE |
|---|---|---|---|---|
| Official internal random split | its own 354/76/76 | 0.880 | 2.62 | 4.06 |
| Matched-split rerun | same indices as the main model | 0.802 | 3.35 | 5.21 |

Matched-split configuration (`cgcnn_matched_config.txt`): L1Loss(MAE), Adam lr=1e-3, 50 epochs,
batch 32, n_conv=3 / atom_fea_len=64 / h_fea_len=128 / n_h=1, target normalisation uses training-set statistics only.

## Files

- `train_cgcnn_matched.py`: matched-split rerun
- `cgcnn_matched_config.txt`: full configuration record of this run
- `cgcnn_matched_test_predictions.csv`: per-sample test-set predictions for the 76 samples
- `cgcnn-master_old/`: official repository (clone it, see the note above)
