# -*- coding: utf-8 -*-
"""Random 5-fold vs strict composition-grouped 5-fold; train, validation and test are isolated as designed."""
import os, sys, importlib.util
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("m1d", os.path.join(HERE, "train_1d_fcn_bn.py"))
m1d = importlib.util.module_from_spec(spec); spec.loader.exec_module(m1d)
CFG = m1d.Config
from tensorflow import keras

SEED, N_FOLDS = 42, 5
TEST_SIZE = 0.2          # matches the per-fold test fraction of KFold


def met(y, p):
    return dict(R2=r2_score(y, p), MAE=mean_absolute_error(y, p),
                RMSE=float(np.sqrt(mean_squared_error(y, p))))


def composition_key(row, elem_cols):
    return "|".join(f"{c}{float(row[c]):.6f}" for c in elem_cols if float(row[c]) > 1e-8)


def train_eval(X, F, Y, tr, va, te, tag):
    m1d.set_seed(SEED)
    model = m1d.build_model(X.shape[1], F.shape[2], "multimodal", CFG.DROPOUT_RATE)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=CFG.LEARNING_RATE), loss="mae")
    ck = f"_tmp_{tag}.weights.h5"
    cb = keras.callbacks.ModelCheckpoint(ck, monitor="val_loss", save_best_only=True,
                                         save_weights_only=True, verbose=0)
    model.fit([X[tr], F[tr]], Y[tr], validation_data=([X[va], F[va]], Y[va]),
              epochs=CFG.EPOCHS, batch_size=CFG.BATCH_SIZE, shuffle=True,
              callbacks=[cb], verbose=0)
    model.load_weights(ck); os.remove(ck)
    p = model.predict([X[te], F[te]], verbose=0).reshape(-1)
    return met(Y[te].reshape(-1), p)


def main():
    m1d.set_seed(SEED)
    loader = m1d.XRDFeatureDataLoader(CFG.LABEL_CSV_PATH, CFG.XRD_CSV_DIR, CFG.FEATURE_CSV_PATH,
                                      CFG.NORMALIZE_XRD, CFG.NORMALIZE_FEATURES)
    ids, X, F, Y = loader.load_all()
    feat = pd.read_csv(CFG.FEATURE_CSV_PATH)
    id_col = feat.columns[0]
    feat[id_col] = feat[id_col].astype(str).str.strip()
    elem_cols = [c for c in feat.columns if c not in (id_col, "formula")]
    k = {str(r[id_col]): composition_key(r, elem_cols) for _, r in feat.iterrows()}
    groups = np.array([k.get(s, s) for s in ids])

    idx = np.arange(len(Y))
    rows = []

    # ---- random 5-fold: train/validation may share compositions; test folds are disjoint and cover all samples ----
    for f, (trv, te) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(idx)):
        va_rel = CFG.VAL_RATIO / (CFG.VAL_RATIO + CFG.TRAIN_RATIO)
        tr, va = train_test_split(trv, test_size=va_rel, random_state=SEED, shuffle=True)
        m = train_eval(X, F, Y, tr, va, te, f"rnd{f}")
        rows.append(dict(scheme="Random KFold", fold=f + 1, n_train=len(tr),
                         n_val=len(va), n_test=len(te), **m))
        print(f"[Random  {f+1}] R2={m['R2']:.4f} MAE={m['MAE']:.3f}")

    # ---- strict composition-grouped 5-fold: train, validation and test share no composition ----
    for f, (rest, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(idx, groups=groups)):
        va_rel = CFG.VAL_RATIO / (CFG.VAL_RATIO + CFG.TRAIN_RATIO)
        val_splitter = GroupShuffleSplit(n_splits=1, test_size=va_rel,
                                         random_state=SEED + f)
        tr_local, va_local = next(val_splitter.split(rest, groups=groups[rest]))
        tr, va = rest[tr_local], rest[va_local]
        assert not (set(groups[tr]) & set(groups[va]))
        assert not (set(groups[tr]) & set(groups[te]))
        assert not (set(groups[va]) & set(groups[te]))
        m = train_eval(X, F, Y, tr, va, te, f"grp{f}")
        rows.append(dict(scheme="Grouped by composition", fold=f + 1, n_train=len(tr),
                         n_val=len(va), n_test=len(te), **m))
        print(f"[Grouped {f+1}] R2={m['R2']:.4f} MAE={m['MAE']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv("exp_cv_grouped.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 56)
    summary = []
    for s in df.scheme.unique():
        d = df[df.scheme == s]
        row = dict(scheme=s, R2_mean=d.R2.mean(), R2_sd=d.R2.std(ddof=1),
                   MAE_mean=d.MAE.mean(), MAE_sd=d.MAE.std(ddof=1),
                   RMSE_mean=d.RMSE.mean(), RMSE_sd=d.RMSE.std(ddof=1))
        summary.append(row)
        print(f"{s:24s} R2={row['R2_mean']:.4f}+/-{row['R2_sd']:.4f}  "
              f"MAE={row['MAE_mean']:.3f}+/-{row['MAE_sd']:.3f}")
    pd.DataFrame(summary).to_csv("exp_cv_summary.csv", index=False, encoding="utf-8-sig")
    print("The random folds and the grouped folds are not in one-to-one correspondence, so per-fold paired differences are not computed.")
    print("Saved exp_cv_grouped.csv / exp_cv_summary.csv")


if __name__ == "__main__":
    main()