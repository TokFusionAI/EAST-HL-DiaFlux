"""Calibration of the raw diamagnetic-loop flux against the EFIT stored energy.

    python -m lhdetect.loop_physics

Ideal compensated loop (circular approximation):
    Phi * Bt = mu0^2 Ip^2 / (8 pi) - mu0 W / (3 pi R)
so W is linear in Phi*Bt and Ip^2.  The raw channel has an unknown gain, an offset and a slow drift,
which are calibrated here with five-fold cross-validation grouped by discharge.

Estimator (no EFIT at inference time):
    W[kJ] = a * Phi_sub[mWb] * |Bt|[T] + b * Ip[MA]^2 + c (+ k * dI_CS[10 kA])
"""

import json

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.model_selection import GroupKFold

from .cache import dataset_shots, load
from .config import CS, LOOP, LOOP_DIR, PRE_WINDOW
from .loop_table import load_table, pre_mean

MU0 = 4e-7 * np.pi
R0 = 1.85  # fixed major radius (m); no equilibrium input
B_TH = 3 * R0 * MU0 / 8 * 1e9  # kJ per MA^2, ideal loop
CONST_FILE = LOOP_DIR / "w_loop_constants.json"

# estimator variants: columns of the W regression (kJ)
MODELS = {
    "base": ["b_phi", "ip2", "one"],
    "cs": ["b_phi", "ip2", "one", "dCS"],  # with the drift term; equation (4) of the paper
}
RECOMMENDED = "cs"


# ----------------------------------------------------------------------------- features
def add_features(tab):
    t = tab.copy()
    t["Bt"] = t["efit_BCENTR"].abs()
    t["W"] = t["efit_WMHD"] * 1e-3
    t["ip2"] = (t["LMSIP"] * 1e-6) ** 2
    t["one"] = 1.0
    t["phi"] = t[LOOP] * 1e3  # Phi_sub (mWb)
    t["b_phi"] = t["phi"] * t["Bt"]
    t["dCS"] = pd.DataFrame({k: (t[k] - t[f"{k}_pre"]) * 1e-4 for k in CS}).mean(axis=1)  # 10 kA
    # ideal-loop terms in mWb
    t["x_ip"] = MU0**2 * t["LMSIP"] ** 2 / (8 * np.pi * t["Bt"]) * 1e3
    t["x_w"] = -MU0 * t["efit_WMHD"] / (3 * np.pi * R0 * t["Bt"]) * 1e3
    t["x_th"] = t["x_ip"] + t["x_w"]
    return t


def select(t):
    """Flat-top points with a converged EFIT; returns (subset, dict of counts)."""
    fin = np.isfinite(t[["W", "ip2", "dCS", "b_phi"]]).all(axis=1)
    ok = t["flat"] & fin & (t["efit_CHISQ"] < 5) & (t["LMSIP"] > 2e5) & (t["W"] > 0)
    info = {"n_all": int(t["flat"].sum()), "n_kept": int(ok.sum()), "n_shots": int(t.loc[ok, "shot"].nunique()),
            "n_chisq_ge5": int((t["flat"] & (t["efit_CHISQ"] >= 5)).sum())}
    return t[ok].copy(), info


def prepare():
    """(flat-top points with features, selection counts)."""
    return select(add_features(load_table()))


# ----------------------------------------------------------------------------- fitting
def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _folds(t, cols, ycol, k=5):
    X = t[cols].to_numpy(float)
    y = t[ycol].to_numpy(float)
    g = t["shot"].to_numpy()
    return X, y, g, GroupKFold(k).split(X, y, g)


def cv_predict(t, cols, ycol="W"):
    """Held-out prediction (five folds grouped by discharge) and the constants fitted on all points."""
    X, y, _, folds = _folds(t, cols, ycol)
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        pred[te] = X[te] @ ols(X[tr], y[tr])
    return pred, ols(X, y)


def fold_coefs(t, cols, ycol="W"):
    """Per-shot dict of constants fitted WITHOUT that shot (same folds as cv_predict)."""
    X, y, g, folds = _folds(t, cols, ycol)
    out = {}
    for tr, te in folds:
        c = ols(X[tr], y[tr])
        for s in np.unique(g[te]):
            out[int(s)] = c
    return out


def metrics(y, p, shot):
    r = pd.Series(np.asarray(y) - np.asarray(p))
    s = pd.Series(np.asarray(shot))
    gm = r.groupby(s).transform("mean")
    return {
        "R2": float(1 - (r**2).sum() / ((y - np.mean(y)) ** 2).sum()),
        "RMSE": float(np.sqrt((r**2).mean())),
        "MAE": float(r.abs().mean()),
        "bias": float(r.mean()),
        "between_shot_std": float(r.groupby(s).mean().std()),
        "within_shot_rms": float(np.sqrt(((r - gm) ** 2).mean())),
    }


# ----------------------------------------------------------------------------- estimator
_OOF = {}


def oof_constants(shot, model=RECOMMENDED):
    """Constants of `model` fitted on the cross-validation folds that exclude `shot` (dict column -> value)."""
    if model not in _OOF:
        _OOF[model] = fold_coefs(prepare()[0], MODELS[model])
    return dict(zip(MODELS[model], map(float, _OOF[model][int(shot)])))


def load_constants(model=RECOMMENDED):
    """Constants of `model` fitted on all points (dict column -> value)."""
    return json.loads(CONST_FILE.read_text())["models"][model]["coef"]


def plasma_current(d):
    """Plasma current (A) on the 1 kHz grid; PCRL01 where LMSIP is missing."""
    return np.where(np.isfinite(d["LMSIP"]), d["LMSIP"], d["PCRL01"]).astype(np.float64)


def phi_sub(d):
    """Baseline-subtracted raw loop flux (mWb) on the 1 kHz grid."""
    return (d[LOOP].astype(np.float64) - d["meta"]["phi_pre"]) * 1e3


def w_loop(d, bt, coef=None, phi=None):
    """Reconstruction-free stored energy (kJ) on the 1 kHz grid d['t'].

    d    : dict from lhdetect.cache.load(shot)
    bt   : |toroidal field| on axis (T), scalar
    coef : constants (dict column -> value); default: the saved constants of the recommended model
    phi  : flux (mWb) to use instead of Phi_sub, e.g. a detector threshold
    Inputs used: raw loop channel, plasma current, PF1-6 currents. No EFIT.
    """
    c = load_constants() if coef is None else coef
    x = {"b_phi": (phi_sub(d) if phi is None else phi) * abs(bt), "ip2": (plasma_current(d) * 1e-6) ** 2, "one": 1.0}
    if "dCS" in c:
        x["dCS"] = np.mean([d[k].astype(np.float64) - pre_mean(d, k) for k in CS], axis=0) * 1e-4
    return sum(v * x[name] for name, v in c.items())


# ----------------------------------------------------------------------------- analyses
def linearity(t):
    """Physics direction: Phi_sub[mWb] = g * (x_ip + x_w) + c (+ k dI_CS), ideal-loop terms with R = 1.85 m."""
    rows = []
    for name, cols in [("W only", ["x_w", "one"]), ("single gain", ["x_th", "one"]),
                       ("single gain + CS", ["x_th", "one", "dCS"])]:
        p, c = cv_predict(t, cols, "phi")
        m = metrics(t["phi"].to_numpy(), p, t["shot"])
        rows.append({"model": name, "R2": m["R2"], "RMSE_mWb": m["RMSE"], "gain": c[0], "offset_mWb": c[1],
                     "k_CS_mWb_per_10kA": c[cols.index("dCS")] if "dCS" in cols else np.nan})
    return pd.DataFrame(rows)


def estimators(t):
    """Held-out accuracy of the loop estimates and of real-time EFIT against offline EFIT (table 1)."""
    rows, consts = [], {}
    W = t["W"].to_numpy()
    for name, cols in MODELS.items():
        p, c = cv_predict(t, cols, "W")
        rows.append({"model": name, "n_const": len(cols), **metrics(W, p, t["shot"])})
        consts[name] = {"coef": dict(zip(cols, map(float, c)))}
    rows.append({"model": "rt-EFIT", "n_const": 0, **metrics(W, t["PFSWMHD"].to_numpy() * 1e-3, t["shot"])})
    return pd.DataFrame(rows), consts


def vacuum_pickup(shots):
    """Plasma-free check: the PF set still ramps before breakdown. Slope dPhi/dI_CS per shot (mWb per 10 kA)."""
    rows = []
    for s in shots:
        d = load(s)
        t = d["t"]
        m = (t >= -1.0) & (t <= -0.1)
        I = np.mean([d[k][m] for k in CS], axis=0).astype(float) * 1e-4
        y = d[LOOP][m].astype(float) * 1e3
        ok = np.isfinite(I) & np.isfinite(y)
        if ok.sum() < 200 or np.ptp(I[ok]) < 0.02:
            continue
        rows.append({"shot": s, "k_vac_mWb_per_10kA": np.polyfit(I[ok], y[ok], 1)[0]})
    return pd.DataFrame(rows)


def noise(shots):
    """High-frequency noise of the native 10 kHz flux in the flat-top: rms (mWb) over 10-5000 Hz per shot,
    from a median-averaged Welch spectrum (robust to transitions and ELM bursts)."""
    rows = []
    for s in shots:
        d = load(s)
        if "phi10k" not in d:
            continue
        tt = d["phi10k_t"]
        m = (tt >= max(2.0, d["meta"]["flat_top_start"])) & (tt <= min(9.0, d["meta"]["flat_top_end"]))
        x = d["phi10k"][m].astype(float) * 1e3
        if len(x) < 20000 or not np.isfinite(x).all():
            continue
        f, P = welch(x, fs=1e4, nperseg=8192, detrend="linear", average="median")
        b = (f >= 10) & (f < 5000)
        rows.append({"shot": s, "rms_mWb": float(np.sqrt(np.trapezoid(P[b], f[b])))})
    return pd.DataFrame(rows)


def main():
    LOOP_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    t, info = prepare()
    _, shots = dataset_shots()
    print("selection", info)

    lin = linearity(t)
    lin.to_csv(LOOP_DIR / "linearity.csv", index=False)
    print(lin.round(4).to_string())

    est, consts = estimators(t)
    est.to_csv(LOOP_DIR / "estimators.csv", index=False)
    print(est.round(3).to_string())

    vac = vacuum_pickup(shots)
    nz = noise(shots)
    c = consts[RECOMMENDED]["coef"]
    kj = abs(c["b_phi"]) * t["Bt"].mean()  # kJ per mWb
    CONST_FILE.write_text(json.dumps({
        "formula": "W[kJ] = sum_i coef_i * x_i ; b_phi = Phi_sub[mWb] * |Bt|[T]; ip2 = (Ip[MA])^2; "
                   "dCS = mean_{PF1..6}(I - I_prebreakdown)[10 kA]; one = 1",
        "recommended": RECOMMENDED, "R0_m": R0, "pre_window_s": list(PRE_WINDOW), "selection": info,
        "kJ_per_mWb": kj, "mean_W_kJ": float(t["W"].mean()),
        "b_theory_kJ_per_MA2": B_TH, "b_fit_over_theory": c["ip2"] / B_TH,
        "vacuum_pickup_mWb_per_10kA_median": float(vac["k_vac_mWb_per_10kA"].median()), "vacuum_pickup_n_shots": len(vac),
        "noise_10kHz_mWb_median": float(nz["rms_mWb"].median()), "noise_10kHz_kJ_median": float(nz["rms_mWb"].median() * kj),
        "models": consts,
    }, indent=1))
    print(CONST_FILE.read_text())


if __name__ == "__main__":
    main()
