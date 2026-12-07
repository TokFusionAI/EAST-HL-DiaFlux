"""Discharge-bootstrap uncertainties.

    python -m lhdetect.uncertainty

1. Balanced accuracy of each detector input from the stored out-of-fold predictions (oof.pkl),
   with a bootstrap over discharges, and paired differences between inputs on the same resamples.
2. The two separately fitted gains of the diamagnetic relation (Ip^2 and W terms, with the drift term),
   with a bootstrap over discharges.
"""

import pickle

import numpy as np
import pandas as pd

from .config import DET_DIR, LOOP_DIR
from .loop_physics import ols, prepare

N_BOOT = 10000
INPUTS = ["loop-A", "loop-B", "loop_raw-A", "wmhd-A", "ne-A"]
PAIRS = [("loop-A", "ne-A"), ("loop-A", "loop_raw-A"), ("loop-A", "wmhd-A")]


def _ci(x):
    return np.percentile(x, [2.5, 97.5])


def ba_bootstrap(n_boot=N_BOOT, seed=0):
    """Point estimate: BA averaged over the CV repeats. Bootstrap: resample discharges with replacement."""
    with open(DET_DIR / "oof.pkl", "rb") as f:  # written by detector_eval.run_cv (trusted, local intermediate)
        d = pickle.load(f)
    df, oof = d["df"], d["oof"]
    y = df["y"].to_numpy()
    shots, sidx = np.unique(df["shot"].to_numpy(), return_inverse=True)
    ns = len(shots)
    nh = np.bincount(sidx, weights=y, minlength=ns)
    nl = np.bincount(sidx, weights=~y, minlength=ns)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(ns, np.full(ns, 1.0 / ns), size=n_boot).astype(float)  # (B, shots) resample counts
    boot, point, wrong = {}, {}, {}
    for name in INPUTS:
        o = oof[name]  # (rep, slices)
        ch = np.stack([np.bincount(sidx, weights=o[r] & y, minlength=ns) for r in range(len(o))])  # (rep, shots)
        cl = np.stack([np.bincount(sidx, weights=~o[r] & ~y, minlength=ns) for r in range(len(o))])
        point[name] = float(np.mean(0.5 * (ch.sum(1) / nh.sum() + cl.sum(1) / nl.sum())))
        wrong[name] = float((o != y).sum(1).mean())
        bh = (w @ ch.T) / (w @ nh)[:, None]  # (B, rep)
        bl = (w @ cl.T) / (w @ nl)[:, None]
        boot[name] = (0.5 * (bh + bl)).mean(1)
    rows = []
    for name in INPUTS:
        lo, hi = _ci(boot[name])
        rows.append(dict(quantity=name, kind="BA", estimate=point[name], ci_lo=lo, ci_hi=hi, n_wrong_mean=wrong[name]))
    for a, b in PAIRS:
        lo, hi = _ci(boot[a] - boot[b])
        rows.append(dict(quantity=f"{a} - {b}", kind="paired difference", estimate=point[a] - point[b], ci_lo=lo,
                         ci_hi=hi, n_wrong_mean=wrong[a] - wrong[b]))
    return pd.DataFrame(rows)


def gain_bootstrap(n_boot=2000, seed=0):
    """Separate gains on the Ip^2 and W terms: Phi_sub = g_ip x_ip + g_w x_w + c + k dCS."""
    t, _ = prepare()
    shots = np.sort(t["shot"].unique())
    groups = t.groupby("shot").indices
    y = t["phi"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx_b = [np.concatenate([groups[s] for s in rng.choice(shots, len(shots))]) for _ in range(n_boot)]
    cols = ["x_ip", "x_w", "one", "dCS"]
    X = t[cols].to_numpy(float)
    c0 = ols(X, y)
    bs = np.array([ols(X[i], y[i]) for i in idx_b])
    rows = []
    for j, col in enumerate(cols):
        lo, hi = _ci(bs[:, j])
        rows.append(dict(term=col, estimate=c0[j], ci_lo=lo, ci_hi=hi))
    lo, hi = _ci(bs[:, 0] - bs[:, 1])
    rows.append(dict(term="g_ip - g_w", estimate=c0[0] - c0[1], ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows)
    ip = t.groupby("shot")["LMSIP"].mean() * 1e-3  # kA
    out["n_shots_off_400kA"] = int(((ip - 400).abs() >= 15).sum())  # these fix the Ip^2 gain
    return out


def main():
    pd.set_option("display.width", 250, "display.max_columns", 30)
    ba = ba_bootstrap()
    ba.to_csv(DET_DIR / "ba_bootstrap.csv", index=False, float_format="%.5f")
    print(ba.round(4).to_string())
    gb = gain_bootstrap()
    gb.to_csv(LOOP_DIR / "gain_bootstrap.csv", index=False, float_format="%.5f")
    print(gb.round(4).to_string())


if __name__ == "__main__":
    main()
