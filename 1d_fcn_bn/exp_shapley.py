# -*- coding: utf-8 -*-
"""
R1.6 modality-contribution decomposition: two-modality Shapley (equivalent to LMG) decomposition + bootstrap confidence intervals

Three analyses:
  1. Shapley decomposition from the four R2 values reported in the paper (pure arithmetic, reproducible)
  2. Retrain the three models (xrd_only / mlp_only / multimodal) to verify that the triplet is reproducible
  3. Bootstrap the test set to obtain 95% confidence intervals of the shares
Output: exp_shapley_summary.csv
"""
import os, sys, importlib.util
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("m1d", os.path.join(HERE, "train_1d_fcn_bn.py"))
m1d = importlib.util.module_from_spec(spec); spec.loader.exec_module(m1d)
CFG = m1d.Config
from tensorflow import keras

SEED, B = 42, 2000
# Values reported in the paper (Tables 1 / 4): v(empty)=0, XRD-only, Comp-only, Multimodal
PAPER = dict(v_none=0.0, v_xrd=0.155, v_comp=0.773, v_both=0.887)


def shapley2(v_none, v_xrd, v_comp, v_both):
    """Two-modality Shapley: additive by construction, phi_xrd + phi_comp = v_both - v_none"""
    phi_xrd = 0.5 * ((v_xrd - v_none) + (v_both - v_comp))
    phi_comp = 0.5 * ((v_comp - v_none) + (v_both - v_xrd))
    total = phi_xrd + phi_comp
    return phi_xrd, phi_comp, total, (v_both - v_xrd - v_comp + v_none)


def inputs_for(mt, X, F, idx):
    if mt == "xrd_only": return X[idx]
    if mt == "mlp_only": return F[idx]
    return [X[idx], F[idx]]


def train_predict(mt, X, F, Y, tr, va, te, tag):
    m1d.set_seed(SEED)
    model = m1d.build_model(X.shape[1], F.shape[2], mt, CFG.DROPOUT_RATE)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=CFG.LEARNING_RATE), loss="mae")
    ck = f"_tmp_shp_{tag}.weights.h5"
    cb = keras.callbacks.ModelCheckpoint(ck, monitor="val_loss", save_best_only=True,
                                         save_weights_only=True, verbose=0)
    model.fit(inputs_for(mt, X, F, tr), Y[tr],
              validation_data=(inputs_for(mt, X, F, va), Y[va]),
              epochs=CFG.EPOCHS, batch_size=CFG.BATCH_SIZE, shuffle=True,
              callbacks=[cb], verbose=0)
    model.load_weights(ck); os.remove(ck)
    return model.predict(inputs_for(mt, X, F, te), verbose=0).reshape(-1)


def main():
    print("=" * 62)
    print("1. Shapley decomposition from the values reported in the paper (pure arithmetic)")
    print("=" * 62)
    px, pc, tot, inter = shapley2(**PAPER)
    print(f"  v(XRD)={PAPER['v_xrd']:.3f}  v(Comp)={PAPER['v_comp']:.3f}  "
          f"v(both)={PAPER['v_both']:.3f}")
    print(f"  phi_XRD  = {px:.4f}  ({px / tot * 100:5.1f}%)")
    print(f"  phi_Comp = {pc:.4f}  ({pc / tot * 100:5.1f}%)")
    print(f"  Total      = {tot:.4f}  (should equal v(both): {PAPER['v_both']:.4f})")
    print(f"  Interaction = {inter:+.4f}  (negative = partial redundancy between the two modalities)")

    rows = [dict(source="paper-reported", phi_xrd=px, phi_comp=pc,
                 share_xrd=px / tot, share_comp=pc / tot, interaction=inter,
                 r2_xrd=PAPER["v_xrd"], r2_comp=PAPER["v_comp"], r2_both=PAPER["v_both"])]

    print("\n" + "=" * 62)
    print("2. Retrain the three models to verify reproducibility")
    print("=" * 62)
    m1d.set_seed(SEED)
    loader = m1d.XRDFeatureDataLoader(CFG.LABEL_CSV_PATH, CFG.XRD_CSV_DIR, CFG.FEATURE_CSV_PATH,
                                      CFG.NORMALIZE_XRD, CFG.NORMALIZE_FEATURES)
    ids, X, F, Y = loader.load_all()
    idx = np.arange(len(Y))
    tr, tmp = train_test_split(idx, test_size=1 - CFG.TRAIN_RATIO, random_state=SEED, shuffle=True)
    va, te = train_test_split(tmp, train_size=CFG.VAL_RATIO / (CFG.VAL_RATIO + CFG.TEST_RATIO),
                              random_state=SEED, shuffle=True)
    yte = Y[te].reshape(-1)

    preds = {}
    for mt in ["xrd_only", "mlp_only", "multimodal"]:
        p = train_predict(mt, X, F, Y, tr, va, te, mt)
        preds[mt] = p
        print(f"  {mt:12s} R2={r2_score(yte, p):.4f}  MAE={mean_absolute_error(yte, p):.3f}")

    v_x = r2_score(yte, preds["xrd_only"])
    v_c = r2_score(yte, preds["mlp_only"])
    v_b = r2_score(yte, preds["multimodal"])
    px2, pc2, tot2, inter2 = shapley2(0.0, v_x, v_c, v_b)
    print(f"\n  Recomputed Shapley: phi_XRD={px2:.4f} ({px2 / tot2 * 100:.1f}%)  "
          f"phi_Comp={pc2:.4f} ({pc2 / tot2 * 100:.1f}%)  interaction={inter2:+.4f}")
    rows.append(dict(source="recomputed", phi_xrd=px2, phi_comp=pc2,
                     share_xrd=px2 / tot2, share_comp=pc2 / tot2, interaction=inter2,
                     r2_xrd=v_x, r2_comp=v_c, r2_both=v_b))

    print("\n" + "=" * 62)
    print(f"3. Test-set bootstrap (B={B}) for confidence intervals of the shares")
    print("=" * 62)
    rng = np.random.default_rng(SEED)
    n = len(yte)
    sx, sc, ix = [], [], []
    for _ in range(B):
        b = rng.integers(0, n, n)
        try:
            a = r2_score(yte[b], preds["xrd_only"][b])
            c = r2_score(yte[b], preds["mlp_only"][b])
            m = r2_score(yte[b], preds["multimodal"][b])
        except Exception:
            continue
        p1, p2, t, i2 = shapley2(0.0, a, c, m)
        if abs(t) < 1e-9:
            continue
        sx.append(p1 / t); sc.append(p2 / t); ix.append(i2)

    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    print(f"  XRD share  {np.mean(sx) * 100:5.1f}%  95% CI [{ci(sx)[0] * 100:.1f}, {ci(sx)[1] * 100:.1f}]%")
    print(f"  Comp share {np.mean(sc) * 100:5.1f}%  95% CI [{ci(sc)[0] * 100:.1f}, {ci(sc)[1] * 100:.1f}]%")
    print(f"  Interaction {np.mean(ix):+.4f}  95% CI [{ci(ix)[0]:+.4f}, {ci(ix)[1]:+.4f}]")
    rows.append(dict(source="bootstrap-mean", phi_xrd=np.nan, phi_comp=np.nan,
                     share_xrd=float(np.mean(sx)), share_comp=float(np.mean(sc)),
                     interaction=float(np.mean(ix)),
                     share_xrd_lo=ci(sx)[0], share_xrd_hi=ci(sx)[1],
                     share_comp_lo=ci(sc)[0], share_comp_hi=ci(sc)[1],
                     r2_xrd=np.nan, r2_comp=np.nan, r2_both=np.nan))

    pd.DataFrame(rows).to_csv("exp_shapley_summary.csv", index=False, encoding="utf-8-sig")
    print("\nSaved exp_shapley_summary.csv")


if __name__ == "__main__":
    main()