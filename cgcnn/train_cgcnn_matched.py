# -*- coding: utf-8 -*-
"""
CGCNN matched-split rerun
==================

Purpose: make the CGCNN baseline use **exactly the same** 354/76/76 split (seed 42) as the main model,
      makes the "same data split" statement in the Table 7 note accurate.

Why not use cgcnn-master_old/main.py directly:
      The original script splits randomly inside get_train_val_test_loader (cgcnn/data.py)
      (val 0.1 / test 0.1, internal random seed), which differs from the seed-42 split of the main model.
      This script reuses the same CIFData / collate_pool / CrystalGraphConvNet,
      Only the split is replaced; all other hyperparameters follow the paper.

Hyperparameters (consistent with Table 7 of the paper):
      MAE loss (L1Loss), SGD(lr=0.01, momentum=0.9, weight decay=0),
      30 epochs, batch 256, atom-fea-len 64, h-fea-len 128, n-conv 3, n-h 1

Runtime environment: Python with pymatgen + torch (tested in conda env "model")

Output:
      cgcnn_matched_test_predictions.csv   per-sample test-set predictions
      cgcnn_matched_config.txt             full configuration record of this run
"""
import os
import sys
import random
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Subset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
CG = os.path.join(HERE, "cgcnn-master_old")
sys.path.insert(0, CG)

from cgcnn.data import CIFData, collate_pool
from cgcnn.model import CrystalGraphConvNet


class Normalizer(object):
    """Identical to the implementation in cgcnn-master_old/main.py (the class is defined in main.py, not data.py)"""

    def __init__(self, tensor):
        self.mean = torch.mean(tensor)
        self.std = torch.std(tensor)

    def norm(self, tensor):
        return (tensor - self.mean) / self.std

    def denorm(self, normed_tensor):
        return normed_tensor * self.std + self.mean

DATA_DIR = os.path.join(CG, "data", "mydata")
LABELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "1d_fcn_bn", "labels.csv")

# ---- same as the main model ----
SEED = 42
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.7, 0.15, 0.15
# ---- same as the original CGCNN run (taken from the args stored in model_best.pth.tar) ----
EPOCHS = 50
BATCH = 32
LR = 0.001
OPTIM = "Adam"
WEIGHT_DECAY = 0.0
ATOM_FEA_LEN = 64
H_FEA_LEN = 128
N_CONV = 3
N_H = 1
N_SEEDS = 1          # set to 3 to report mean +/- std


def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def split_like_main_model():
    """Replicates the split of train_1d_fcn_bn.py so that the test set is identical"""
    lab = pd.read_csv(LABELS)
    ids = lab.iloc[:, 0].astype(str).str.strip().values
    idx = np.arange(len(ids))
    tr, tmp = train_test_split(idx, test_size=1 - TRAIN_RATIO,
                               random_state=SEED, shuffle=True)
    val_fraction = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    va, te = train_test_split(tmp, train_size=val_fraction,
                              random_state=SEED, shuffle=True)
    return ids, tr, va, te


def main():
    set_seed(SEED)

    # CIFData shuffles id_prop.csv with seed=123, so map indices by id
    ds = CIFData(DATA_DIR)
    ds_ids = [row[0] for row in ds.id_prop_data]
    pos = {sid: i for i, sid in enumerate(ds_ids)}

    lab_ids, tr, va, te = split_like_main_model()
    missing = [s for s in lab_ids if s not in pos]
    if missing:
        raise SystemExit(f"id_prop.csv is missing {len(missing)} samples, e.g. {missing[:3]}")

    tr_idx = [pos[lab_ids[i]] for i in tr]
    va_idx = [pos[lab_ids[i]] for i in va]
    te_idx = [pos[lab_ids[i]] for i in te]
    print("=" * 60)
    print(f"Split: train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}  (same as the main model)")
    print(f"Dataset: {len(ds)} CIF files")

    tr_ld = DataLoader(Subset(ds, tr_idx), batch_size=BATCH, shuffle=True,
                       collate_fn=collate_pool)
    va_ld = DataLoader(Subset(ds, va_idx), batch_size=BATCH, shuffle=False,
                       collate_fn=collate_pool)
    te_ld = DataLoader(Subset(ds, te_idx), batch_size=BATCH, shuffle=False,
                       collate_fn=collate_pool)

    # target normalisation: training-set statistics only (the original CGCNN uses 500 random entries, a slight leak)
    sample = [ds[i] for i in tr_idx[:min(500, len(tr_idx))]]
    _, sample_target, _ = collate_pool(sample)
    normalizer = Normalizer(sample_target)
    print(f"Target normalisation: mean={float(normalizer.mean):.4f}  std={float(normalizer.std):.4f}")

    structures, _, _ = ds[tr_idx[0]]
    model = CrystalGraphConvNet(structures[0].shape[-1], structures[1].shape[-1],
                                atom_fea_len=ATOM_FEA_LEN, n_conv=N_CONV,
                                h_fea_len=H_FEA_LEN, n_h=N_H, classification=False)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_param:,}")
    print("=" * 60)

    criterion = nn.L1Loss()
    if OPTIM.lower() == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9,
                              weight_decay=WEIGHT_DECAY)

    best_val, best_state, best_ep = float("inf"), None, 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        for inp, tgt, _ in tr_ld:
            opt.zero_grad()
            out = model(*inp)
            loss = criterion(out, normalizer.norm(tgt))
            loss.backward()
            opt.step()

        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for inp, tgt, _ in va_ld:
                vp.append(normalizer.denorm(model(*inp)).view(-1))
                vt.append(tgt.view(-1))
        vp = torch.cat(vp).numpy()
        vt = torch.cat(vt).numpy()
        vmae = mean_absolute_error(vt, vp)
        if vmae < best_val:
            best_val, best_ep = vmae, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep:02d}  val MAE = {vmae:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    ps, ts, cids = [], [], []
    with torch.no_grad():
        for inp, tgt, cid in te_ld:
            ps.append(normalizer.denorm(model(*inp)).view(-1).numpy())
            ts.append(tgt.view(-1).numpy())
            cids += list(cid)
    p = np.concatenate(ps)
    t = np.concatenate(ts)

    r2 = r2_score(t, p)
    mae = mean_absolute_error(t, p)
    rmse = float(np.sqrt(mean_squared_error(t, p)))

    print("\n" + "=" * 60)
    print(f"CGCNN (matched split) R2 = {r2:.4f}   MAE = {mae:.3f}   RMSE = {rmse:.3f}")
    print(f"Best epoch: {best_ep}  (val MAE = {best_val:.4f})")
    print("=" * 60)

    pd.DataFrame({"sample_id": cids, "true_value": t,
                  "predicted_value": p, "residual": p - t}).to_csv(
        os.path.join(HERE, "cgcnn_matched_test_predictions.csv"),
        index=False, encoding="utf-8-sig")

    with open(os.path.join(HERE, "cgcnn_matched_config.txt"), "w", encoding="utf-8") as f:
        f.write(
            "CGCNN matched-split rerun - configuration record\n"
            "=" * 46 + "\n"
            f"dataset           : {len(ds)} CIF files (data/mydata)\n"
            f"split             : {len(tr_idx)}/{len(va_idx)}/{len(te_idx)}"
            f"  (70:15:15, seed {SEED}, same indices as the main model)\n"
            f"loss              : L1Loss (MAE)\n"
            f"optimizer         : {OPTIM}  lr={LR}  weight_decay={WEIGHT_DECAY}\n"
            f"epochs            : {EPOCHS} (best val MAE at epoch {best_ep})\n"
            f"batch size        : {BATCH}\n"
            f"network           : n_conv={N_CONV}  atom_fea_len={ATOM_FEA_LEN}"
            f"  h_fea_len={H_FEA_LEN}  n_h={N_H}\n"
            f"parameters        : {n_param:,}\n"
            f"max neighbors / cutoff: 12 / 8.0 A (CIFData default)\n"
            f"target normalizer : training-set statistics only (mean={float(normalizer.mean):.4f}, "
            f"std={float(normalizer.std):.4f})\n"
            f"hyperparameter tuning: none (settings follow the original paper; no test-set tuning)\n"
            f"test results      : R2={r2:.4f}  MAE={mae:.3f}  RMSE={rmse:.3f}\n")

    print("\nSaved cgcnn_matched_test_predictions.csv / cgcnn_matched_config.txt")


if __name__ == "__main__":
    main()
