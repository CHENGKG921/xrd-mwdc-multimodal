# -*- coding: utf-8 -*-
"""Supplementary counting-noise experiment: Poisson statistics + more repetitions, replacing the original additive Gaussian model"""
import os, sys, importlib.util
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("m1d", os.path.join(HERE, "train_1d_fcn_bn.py"))
m1d = importlib.util.module_from_spec(spec); spec.loader.exec_module(m1d)
CFG = m1d.Config

SEED, N_REP = 42, 20
PHOTONS = [1e6, 3e5, 1e5, 3e4, 1e4, 3e3, 1e3]   # total counts per pattern

def met(y, p):
    return dict(R2=r2_score(y, p), MAE=mean_absolute_error(y, p),
                RMSE=float(np.sqrt(mean_squared_error(y, p))))

def poisson_counts(v, n_photons, rng):
    """Poisson sampling with the expected total count n_photons of the whole pattern."""
    area = float(np.clip(v, 0, None).sum())
    if area <= 0:
        return np.zeros_like(v, dtype=np.float32)
    lam = np.clip(v, 0, None) / area * n_photons
    out = rng.poisson(lam).astype(np.float32) / n_photons
    m = out.max()
    return out / m if m > 0 else out

def gauss_add(v, rel, rng):
    out = v + rng.normal(0, rel * max(v.max(), 1e-9), v.shape)
    out = np.clip(out, 0, None)
    m = out.max()
    return out / m if m > 0 else out

def main():
    m1d.set_seed(SEED)
    loader = m1d.XRDFeatureDataLoader(CFG.LABEL_CSV_PATH, CFG.XRD_CSV_DIR, CFG.FEATURE_CSV_PATH,
                                      CFG.NORMALIZE_XRD, CFG.NORMALIZE_FEATURES)
    ids, X, F, Y = loader.load_all()
    idx = np.arange(len(Y))
    tr, tmp = train_test_split(idx, test_size=1-CFG.TRAIN_RATIO, random_state=SEED, shuffle=True)
    va, te = train_test_split(tmp, train_size=CFG.VAL_RATIO/(CFG.VAL_RATIO+CFG.TEST_RATIO),
                              random_state=SEED, shuffle=True)
    model = m1d.build_model(X.shape[1], F.shape[2], "multimodal", CFG.DROPOUT_RATE)
    model.load_weights("best_model.weights.h5")
    Xte, Fte, yte = X[te], F[te], Y[te].reshape(-1)
    base = met(yte, model.predict([Xte, Fte], verbose=0).reshape(-1))
    print(f"[baseline] R2={base['R2']:.4f} MAE={base['MAE']:.3f}")

    rng = np.random.default_rng(SEED)
    rows = []
    for label, fn, levels in [
        ("Poisson counting", poisson_counts, PHOTONS),
        ("Additive Gaussian", gauss_add, [0.02, 0.05, 0.10, 0.20]),
    ]:
        for lv in levels:
            reps = []
            for _ in range(N_REP):
                Xp = Xte.copy()
                for i in range(len(Xp)):
                    Xp[i, :, 0] = fn(Xte[i, :, 0], lv, rng)
                reps.append(met(yte, model.predict([Xp, Fte], verbose=0).reshape(-1)))
            m = {k: float(np.mean([r[k] for r in reps])) for k in reps[0]}
            s = {k: float(np.std([r[k] for r in reps])) for k in reps[0]}
            rows.append(dict(model=label, level=lv, R2=m["R2"], R2_sd=s["R2"],
                             MAE=m["MAE"], RMSE=m["RMSE"], delta_R2=m["R2"]-base["R2"]))
            print(f"{label:20s} {lv:9.0f}  R2={m['R2']:.4f}+/-{s['R2']:.4f}  MAE={m['MAE']:.3f}")

    pd.DataFrame(rows).to_csv("exp_noise_results.csv", index=False, encoding="utf-8-sig")
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    d = df[df.model == "Poisson counting"]
    ax.errorbar(d.level, d.R2, yerr=d.R2_sd, marker="o", ms=4, lw=1.4,
                capsize=2, label="Poisson counting noise")
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.axhline(base["R2"], ls="--", lw=1, color="0.5")
    ax.set_xlabel("Total counts per pattern")
    ax.set_ylabel(r"$R^2$")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("exp_noise_curve.png", dpi=300)
    print("\nSaved exp_noise_results.csv / exp_noise_curve.png")

if __name__ == "__main__":
    main()