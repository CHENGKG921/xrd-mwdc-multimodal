# predictions - results for each fusion configuration

| Subdirectory | Configuration | Paper location |
|---|---|---|
| `1d_cnn/` | 1D FCN branch | Table 1 |
| `gate/` | gate fusion | Table 5 |
| `attention/` | attention fusion | Table 5, Fig. 10 |
| `best_2d_concat/` | 2D CNN + concat (with weights and training history) | Table 1, Table 5 |

Each subdirectory contains `test_predictions.csv` (per-sample test-set predictions) and `training_metrics.csv` (per-epoch metrics);
`best_2d_concat/` also contains `best_model.pth`, `model.pth` and `training_history.pkl`.
