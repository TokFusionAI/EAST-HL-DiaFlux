"""Label-free thresholds for the detectors, with two control rules.

    python -m lhdetect.label_free [n_boot]

A rule sees only unlabelled flat-top samples of the filtered input (tau = 100 ms), pooled over discharges
(every 20 ms from the flat-top start). It returns the comparator centre c; the hysteresis is
h = 10 % of the separation of the two cluster centres. Labels are used only to score the result.

Rules
  midpoint : two-means on the pooled samples, c = midpoint of the cluster centres (the rule of the paper)
  quantile : two-means, c = midpoint of the L cluster's 90th and the H cluster's 10th percentile
  gmm      : two-component Gaussian mixture, c = equal-posterior boundary between the means

Uncertainty: discharge bootstrap of the whole rule (pool and scoring slices resampled together).
"""

import sys

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from .config import DET_DIR
from .detector import channel, ema, schmitt, slice_index
from .detector_eval import load_all, slice_table

TAU = 0.1
RULES = ("midpoint", "quantile", "gmm")
H_FRAC = 0.1
STRIDE = 20  # pool every 20 ms of flat-top
INPUTS = ("loop-A", "loop-B", "wmhd-A", "ne-A")


def two_means(v):
    lo, hi = np.percentile(v, [25, 75])
    for _ in range(100):
        m = np.abs(v - lo) < np.abs(v - hi)
        lo2, hi2 = v[m].mean(), v[~m].mean()
        if lo2 == lo and hi2 == hi:
            break
        lo, hi = lo2, hi2
    m = np.abs(v - lo) < np.abs(v - hi)
    return lo, hi, m


def recipe(v, rule, seed=0):
    """Pooled samples -> dict(c, h, lo, hi)."""
    lo, hi, m = two_means(v)
    if rule == "midpoint":
        c = 0.5 * (lo + hi)
    elif rule == "quantile":
        c = 0.5 * (np.percentile(v[m], 90) + np.percentile(v[~m], 10))
    elif rule == "gmm":
        g = GaussianMixture(2, means_init=[[lo], [hi]], random_state=seed).fit(v[:, None])
        lo, hi = np.sort(g.means_.ravel())
        xs = np.linspace(lo, hi, 2001)
        p = g.predict_proba(xs[:, None])[:, int(np.argmax(g.means_.ravel()))]
        c = xs[np.argmin(np.abs(p - 0.5))]
    else:
        raise KeyError(rule)
    return dict(c=float(c), h=float(H_FRAC * (hi - lo)), lo=float(lo), hi=float(hi))


def prepare(name, df):
    """Per shot: filtered input, pooled flat-top samples, slice indices and labels."""
    inp, kind = name.split("-")
    out = {}
    for shot, g in df.groupby("shot"):
        d = load_all()[shot]
        y = ema(channel(d, inp, kind), TAU)
        pool = y[d["i0"] :: STRIDE]
        out[shot] = (y, pool[np.isfinite(pool)], slice_index(d["t"], g["time"]), g["y"].to_numpy())
    return out


def score(P, shots, c, h):
    """Balanced accuracy over the slices of `shots` (with repetition)."""
    th = tp = nl = tn = 0
    cache = {}
    for s in shots:
        if s not in cache:
            y, _, isl, lab = P[s]
            st = schmitt(y, c + h, c - h)[0][isl]
            cache[s] = (int((st & lab).sum()), int(lab.sum()), int((~st & ~lab).sum()), int((~lab).sum()))
        a, b, e, f = cache[s]
        tp += a
        th += b
        tn += e
        nl += f
    return 0.5 * (tp / th + tn / nl), tp / th, tn / nl


def run(n_boot=200, seed=0):
    df, _ = slice_table()
    shots = np.array(sorted(df["shot"].unique()))
    rng = np.random.default_rng(seed)
    resamples = [rng.choice(shots, len(shots)) for _ in range(n_boot)]
    rows = []
    for name in INPUTS:
        P = prepare(name, df)
        pool_all = np.concatenate([P[s][1] for s in shots])
        for rule in RULES:
            r = recipe(pool_all, rule)
            ba, rh, rl = score(P, shots, r["c"], r["h"])
            bs = []
            for rs in resamples:
                rb = recipe(np.concatenate([P[s][1] for s in rs]), rule)
                bs.append(score(P, rs, rb["c"], rb["h"])[0])
            rows.append(dict(input=name, rule=rule, ba=ba, h_recall=rh, l_recall=rl,
                             ba_ci_lo=np.percentile(bs, 2.5), ba_ci_hi=np.percentile(bs, 97.5), c=r["c"], h=r["h"],
                             cluster_lo=r["lo"], cluster_hi=r["hi"]))
            print(name, rule, round(ba, 4), flush=True)
    return pd.DataFrame(rows)


def main():
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    pd.set_option("display.width", 250, "display.max_columns", 30)
    res = run(n_boot)
    res.to_csv(DET_DIR / "label_free.csv", index=False, float_format="%.5f")
    print(res.round(4).to_string())


if __name__ == "__main__":
    main()
