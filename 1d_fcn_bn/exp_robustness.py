# -*- coding: utf-8 -*-
"""Robustness analysis, version 3: n=20 random perturbations; Poisson sampling uses the total count of the whole pattern."""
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
DT = (86.91 - 5.0) / (8192 - 1)
STOCHASTIC = {"Strain warp", "Smooth intensity perturbation", "Counting statistics",
              "Lab-standard", "Lab-poor", "Lab-standard + strong intensity perturbation"}


def met(y, p):
    return dict(R2=r2_score(y, p), MAE=mean_absolute_error(y, p),
                RMSE=float(np.sqrt(mean_squared_error(y, p))))


def broaden(v, fwhm):
    if fwhm <= 0: return v.copy()
    s = (fwhm / 2.3548) / DT
    r = max(int(3 * s), 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    return np.convolve(v, k, mode="same")


def zero_shift(v, d):
    n = np.arange(len(v))
    return np.interp(n, n + d / DT, v, left=0.0, right=0.0)


def strain_warp(v, amp, rng):
    n = np.arange(len(v))
    ctrl = rng.normal(0.0, amp / DT, 12)
    return np.interp(n, n + np.interp(n, np.linspace(0, len(v) - 1, 12), ctrl), v, left=0.0, right=0.0)


def add_bg(v, bg):
    return np.clip(v + bg, 0.0, None)


def poisson(v, counts, rng):
    """counts is the expected total count of the whole pattern, not the peak-top bin count."""
    clean = np.clip(v, 0, None)
    area = float(clean.sum())
    if area <= 0:
        return np.zeros_like(v, dtype=np.float32)
    lam = clean / area * counts
    return rng.poisson(lam).astype(np.float32) / counts


def smooth_intensity(v, amp, rng):
    """Smooth 2theta-dependent relative intensity perturbation; not equated with crystallographic preferred orientation."""
    u = np.linspace(-1, 1, len(v))
    w = np.polyval(rng.normal(0.0, amp, 4), u)
    return v * np.exp(w - w.max())


def norm(v):
    m = v.max(); return v / m if m > 0 else v


def apply(v, c, rng):
    out = v.copy()
    if c.get("fwhm"):   out = broaden(out, c["fwhm"])
    if c.get("shift"):  out = zero_shift(out, c["shift"])
    if c.get("warp"):   out = strain_warp(out, c["warp"], rng)
    if c.get("intensity"): out = smooth_intensity(out, c["intensity"], rng)
    out = add_bg(out, c.get("bg", 0.0))
    if c.get("counts"): out = poisson(out, c["counts"], rng)
    return norm(out)


def evaluate(model, Xte, Fte, yte, cond, n_rep, rng):
    reps = []
    for _ in range(n_rep):
        Xp = Xte.copy()
        for i in range(len(Xp)):
            Xp[i, :, 0] = apply(Xte[i, :, 0], cond, rng)
        reps.append(met(yte, model.predict([Xp, Fte], verbose=0).reshape(-1)))
    m = {k: float(np.mean([r[k] for r in reps])) for k in reps[0]}
    s = {k: float(np.std([r[k] for r in reps], ddof=1)) for k in reps[0]}
    return m, s


def main():
    m1d.set_seed(SEED)
    loader = m1d.XRDFeatureDataLoader(CFG.LABEL_CSV_PATH, CFG.XRD_CSV_DIR, CFG.FEATURE_CSV_PATH,
                                      CFG.NORMALIZE_XRD, CFG.NORMALIZE_FEATURES)
    ids, X, F, Y = loader.load_all()
    idx = np.arange(len(Y))
    tr, tmp = train_test_split(idx, test_size=1 - CFG.TRAIN_RATIO, random_state=SEED, shuffle=True)
    va, te = train_test_split(tmp, train_size=CFG.VAL_RATIO / (CFG.VAL_RATIO + CFG.TEST_RATIO),
                              random_state=SEED, shuffle=True)
    model = m1d.build_model(X.shape[1], F.shape[2], "multimodal", CFG.DROPOUT_RATE)
    model.load_weights("best_model.weights.h5")

    Xte, Fte, yte = X[te], F[te], Y[te].reshape(-1)
    base = met(yte, model.predict([Xte, Fte], verbose=0).reshape(-1))
    print(f"[baseline] R2={base['R2']:.4f} MAE={base['MAE']:.3f} RMSE={base['RMSE']:.3f}")

    rng = np.random.default_rng(SEED)
    specs = [
        ("Instrument broadening",  "FWHM (deg)",      "fwhm",   [0.05, 0.10, 0.20, 0.30, 0.50]),
        ("Zero offset",            "offset (deg)",    "shift",  [0.02, 0.05, 0.10, 0.20, 0.30]),
        ("Strain warp",            "amplitude (deg)", "warp",   [0.01, 0.02, 0.05, 0.10]),
        ("Background",             "relative",        "bg",     [0.02, 0.05, 0.10, 0.20]),
        ("Counting statistics",    "total counts",   "counts", [1e6, 1e5, 1e4, 3e3, 1e3]),
        ("Smooth intensity perturbation", "amplitude", "intensity", [0.10, 0.30, 0.50, 1.00]),
    ]

    rows = []
    for fam, unit, key, levels in specs:
        n_rep = N_REP if fam in STOCHASTIC else 1
        for lv in levels:
            m, s = evaluate(model, Xte, Fte, yte, {key: lv}, n_rep, rng)
            rows.append(dict(family=fam, level=lv, unit=unit, n_rep=n_rep,
                             R2=m["R2"], R2_sd=s["R2"], MAE=m["MAE"], MAE_sd=s["MAE"],
                             RMSE=m["RMSE"], delta_R2=m["R2"] - base["R2"]))
            print(f"{fam:24s} {lv:10.3g}  R2={m['R2']:.4f}+/-{s['R2']:.4f}  MAE={m['MAE']:.3f}")

    combos = [
        ("Lab-standard",              dict(fwhm=0.15, shift=0.05, warp=0.02, bg=0.05,
                                           counts=1e4, intensity=0.30)),
        ("Lab-poor",                  dict(fwhm=0.30, shift=0.10, warp=0.05, bg=0.10,
                                           counts=3e3, intensity=0.50)),
        ("Lab-standard + strong intensity perturbation",
                                      dict(fwhm=0.15, shift=0.05, warp=0.02, bg=0.05,
                                           counts=1e4, intensity=1.00)),
    ]
    for name, cond in combos:
        m, s = evaluate(model, Xte, Fte, yte, cond, N_REP, rng)
        rows.append(dict(family=name, level=np.nan, unit="combined", n_rep=N_REP,
                         R2=m["R2"], R2_sd=s["R2"], MAE=m["MAE"], MAE_sd=s["MAE"],
                         RMSE=m["RMSE"], delta_R2=m["R2"] - base["R2"]))
        print(f"{name:24s} {'combined':>10s}  R2={m['R2']:.4f}  MAE={m['MAE']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv("exp_robustness_v3.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.4))
    for ax, (fam, unit, key, levels) in zip(axes.ravel(), specs):
        d = df[df.family == fam]
        ax.errorbar(d.level, d.R2, yerr=d.R2_sd, marker="o", ms=3, lw=1.2, capsize=2,
                    color="#0072B2" if fam in ("Counting statistics", "Smooth intensity perturbation") else "#999999")
        ax.axhline(base["R2"], ls="--", lw=0.8, color="0.6")
        ax.set_ylim(0.82, 0.90)
        if fam == "Counting statistics": ax.set_xscale("log")
        ax.set_title(fam, fontsize=7)
        ax.set_xlabel(unit, fontsize=6.5)
        if ax is axes.ravel()[0]: ax.set_ylabel(r"$R^2$", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("exp_robustness_v3.png", dpi=300)
    print("\nSaved exp_robustness_v3.csv / exp_robustness_v3.png")


if __name__ == "__main__":
    main()