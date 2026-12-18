# -*- coding: utf-8 -*-
"""
R3: identification of same-composition samples, split-leakage check, deduplication and composition-grouped sensitivity experiments

Output:
  exp_composition_groups.csv          composition-group details
  exp_composition_split_check.csv     split overlap check
  exp_composition_summary.csv         metric comparison of the three splits
"""
import os, sys, importlib.util
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupKFold, GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

spec = importlib.util.spec_from_file_location("m1d", os.path.join(HERE, "train_1d_fcn_bn.py"))
m1d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m1d)
CFG = m1d.Config
from tensorflow import keras

SEED = 42
N_GROUP_FOLDS = 5      # number of composition-grouped folds
RUN_BASELINE = True    # whether to reproduce the baseline first (about one full training run)
RUN_GROUPED = False    # the strict grouped 5-fold is run separately by exp_cv_grouped.py


def met(y, p):
    return dict(R2=r2_score(y, p), MAE=mean_absolute_error(y, p),
                RMSE=float(np.sqrt(mean_squared_error(y, p))))


def composition_key(row, elem_cols):
    """Canonical formula from element fractions, independent of writing order, used to identify equal compositions"""
    parts = []
    for c in elem_cols:
        v = float(row[c])
        if v > 1e-8:
            parts.append(f"{c}{v:.6f}")
    return "|".join(parts)


def train_eval(X, F, Y, tr, va, te, seed=SEED, tag=""):
    m1d.set_seed(seed)
    model = m1d.build_model(X.shape[1], F.shape[2], "multimodal", CFG.DROPOUT_RATE)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=CFG.LEARNING_RATE), loss="mae")
    ck = f"_tmp_{tag}_{seed}.weights.h5"
    cb = keras.callbacks.ModelCheckpoint(ck, monitor="val_loss", save_best_only=True,
                                         save_weights_only=True, verbose=0)
    model.fit([X[tr], F[tr]], Y[tr], validation_data=([X[va], F[va]], Y[va]),
              epochs=CFG.EPOCHS, batch_size=CFG.BATCH_SIZE, shuffle=True,
              callbacks=[cb], verbose=0)
    model.load_weights(ck)
    os.remove(ck)
    p = model.predict([X[te], F[te]], verbose=0).reshape(-1)
    return met(Y[te].reshape(-1), p)


def main():
    m1d.set_seed(SEED)
    loader = m1d.XRDFeatureDataLoader(CFG.LABEL_CSV_PATH, CFG.XRD_CSV_DIR, CFG.FEATURE_CSV_PATH,
                                      CFG.NORMALIZE_XRD, CFG.NORMALIZE_FEATURES)
    ids, X, F, Y = loader.load_all()
    ids = np.array(ids)

    feat = pd.read_csv(CFG.FEATURE_CSV_PATH)
    feat.iloc[:, 0] = feat.iloc[:, 0].astype(str).str.strip()
    id_col = feat.columns[0]
    elem_cols = [c for c in feat.columns if c not in (id_col, "formula")]
    keys = {str(r[id_col]): composition_key(r, elem_cols) for _, r in feat.iterrows()}
    groups = np.array([keys.get(s, s) for s in ids])

    # ---------- 1. composition-group details ----------
    g = pd.DataFrame({"sample_id": ids, "y": Y.reshape(-1), "key": groups})
    g["formula"] = g["sample_id"].str.split("_mp-").str[0]
    g["mp_id"] = g["sample_id"].str.extract(r"_mp-(\d+)")
    counts = g["key"].value_counts()
    dup_keys = counts[counts > 1].index
    dup = g[g["key"].isin(dup_keys)].sort_values(["formula", "mp_id"])
    dup.to_csv("exp_composition_groups.csv", index=False, encoding="utf-8-sig")

    print("=" * 64)
    print(f"Total samples {len(g)} | unique compositions {g['key'].nunique()} | duplicate-composition groups {len(dup_keys)} | entries involved {len(dup)}")
    if len(dup):
        print(dup[["formula", "mp_id", "y"]].to_string(index=False))
    print("=" * 64)

    # ---------- 2. composition overlap check under the original split ----------
    idx = np.arange(len(Y))
    tr, tmp = train_test_split(idx, test_size=1 - CFG.TRAIN_RATIO, random_state=SEED, shuffle=True)
    va, te = train_test_split(tmp, train_size=CFG.VAL_RATIO / (CFG.VAL_RATIO + CFG.TEST_RATIO),
                              random_state=SEED, shuffle=True)

    rows = []
    for k in dup_keys:
        pos = {"train": set(groups[tr]), "val": set(groups[va]), "test": set(groups[te])}
        where = [n for n, s in pos.items() if k in s]
        members = g[g["key"] == k]
        if len(where) > 1:
            rows.append(dict(formula=members["formula"].iloc[0], n=len(members),
                             in_train=members["sample_id"].isin(ids[tr]).sum(),
                             in_val=members["sample_id"].isin(ids[va]).sum(),
                             in_test=members["sample_id"].isin(ids[te]).sum(),
                             splits="+".join(where)))
    pd.DataFrame(rows).to_csv("exp_composition_split_check.csv",
                              index=False, encoding="utf-8-sig")
    print(f"Composition groups overlapping across splits: {len(rows)} groups"
          f"({sum('test' in r['splits'] for r in rows)} groups involve the test set)")

    # ---------- 3. model comparison across the three splits ----------
    summary = []

    if RUN_BASELINE:
        m = train_eval(X, F, Y, tr, va, te, tag="base")
        summary.append(dict(setting="Baseline (paper split)", **m))
        print(f"[Baseline]        R2={m['R2']:.4f} MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f}")

    # 3a. decontaminated train/validation: exclude test compositions and remove overlaps within and between train and validation
    test_groups = set(groups[te])
    seen, keep = set(), []
    for i in tr:
        if groups[i] not in test_groups and groups[i] not in seen:
            seen.add(groups[i]); keep.append(i)
    keep_v = []
    for i in va:
        if groups[i] not in test_groups and groups[i] not in seen:
            seen.add(groups[i]); keep_v.append(i)
    tr_d, va_d = np.array(keep, dtype=int), np.array(keep_v, dtype=int)
    assert not (set(groups[tr_d]) & set(groups[va_d]))
    assert not (set(groups[tr_d]) & test_groups)
    assert not (set(groups[va_d]) & test_groups)
    print(f"[Decontaminated] training set {len(tr)} -> {len(tr_d)}, "
          f"validation set {len(va)} -> {len(va_d)}, test set {len(te)} unchanged")
    m = train_eval(X, F, Y, tr_d, va_d, te, tag="decontaminated")
    summary.append(dict(setting="Decontaminated train/val (test unchanged)", **m))
    print(f"[Decontaminated]  R2={m['R2']:.4f} MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f}")

    # 3b. optional: strict composition-grouped split; usually run by the dedicated control script
    if RUN_GROUPED:
        folds = []
        for k, (rest, te_g) in enumerate(GroupKFold(n_splits=N_GROUP_FOLDS).split(idx, groups=groups)):
            va_rel = CFG.VAL_RATIO / (CFG.VAL_RATIO + CFG.TRAIN_RATIO)
            splitter = GroupShuffleSplit(n_splits=1, test_size=va_rel,
                                         random_state=SEED + k)
            tr_local, va_local = next(splitter.split(rest, groups=groups[rest]))
            tr_g, va_g = rest[tr_local], rest[va_local]
            m = train_eval(X, F, Y, tr_g, va_g, te_g, tag=f"grp{k}")
            folds.append(m)
            print(f"[Grouped {k+1}/{N_GROUP_FOLDS}] R2={m['R2']:.4f} MAE={m['MAE']:.3f}")
        fm = {k: (float(np.mean([f[k] for f in folds])), float(np.std([f[k] for f in folds], ddof=1)))
              for k in folds[0]}
        summary.append(dict(setting=f"Grouped by composition ({N_GROUP_FOLDS}-fold)",
                            R2=fm["R2"][0], MAE=fm["MAE"][0], RMSE=fm["RMSE"][0],
                            R2_sd=fm["R2"][1], MAE_sd=fm["MAE"][1], RMSE_sd=fm["RMSE"][1]))
        print(f"[Grouped]         R2={fm['R2'][0]:.4f}+/-{fm['R2'][1]:.4f}  "
              f"MAE={fm['MAE'][0]:.3f}+/-{fm['MAE'][1]:.3f}")

    pd.DataFrame(summary).to_csv("exp_composition_summary.csv",
                                 index=False, encoding="utf-8-sig")
    print("\nSaved: exp_composition_groups.csv / exp_composition_split_check.csv / "
          "exp_composition_summary.csv")


if __name__ == "__main__":
    main()