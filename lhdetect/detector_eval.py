"""Grid evaluation and shot-grouped cross-validation of the causal L/H detectors.

    python -m lhdetect.detector_eval grid     # exhaustive constant grid per shot (cached)
    python -m lhdetect.detector_eval cv       # CV accuracy, tuned and held-out constants, error list
"""

import itertools
import json
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .cache import dataset_shots
from .config import DET_DIR
from .detector import channel, ema, prep_shot, schmitt, slice_index, switch_stats

# constant grid: filter time constant, threshold centre (N_C values between the 10th and 90th percentile of
# the pooled flat-top samples) and hysteresis half-width (fraction of the 5th-95th percentile span S)
TAUS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
H_FRAC = [0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2]
N_C = 33
CONFIGS = [("loop", "A"), ("loop_raw", "A"), ("wmhd", "A"), ("ne", "A"), ("loop", "B")]
N_REP, N_FOLD, TOL = 10, 5, 0.005

_DATA = {}


def slice_table():
    df, shots = dataset_shots()
    df = df[["shot", "time", "rightmode", "Ip", "Pabs", "ne", "wmhd", "diaop1a"]].reset_index(drop=True)
    df["y"] = df["rightmode"] == "H"
    return df, shots


def load_all():
    if not _DATA:
        df, shots = slice_table()
        last = df.groupby("shot")["time"].max()
        for s in shots:
            _DATA[s] = prep_shot(s, t_last=float(last[s]))
    return _DATA


def scales():
    """Label-free scale of each oriented input from pooled flat-top samples: (p10, p90, S)."""
    data = load_all()
    out = {}
    for inp, kind in CONFIGS:
        v = np.concatenate([channel(d, inp, kind)[d["i0"] :: 50] for d in data.values()])
        p5, p10, p90, p95 = np.nanpercentile(v, [5, 10, 90, 95])
        out[(inp, kind)] = (float(p10), float(p90), float(p95 - p5))
    return out


def grid_constants(inp, kind, sc):
    p10, p90, S = sc[(inp, kind)]
    return [dict(tau=tau, c=float(c), h=f * S) for tau in TAUS for c in np.linspace(p10, p90, N_C) for f in H_FRAC]


def separation(name, tau):
    """L-H separation of the filtered input at the labelled slices (median H - median L); a scale only."""
    df, _ = slice_table()
    data = load_all()
    inp, kind = name.split("-")
    vh, vl = [], []
    for shot, g in df.groupby("shot"):
        d = data[shot]
        v = ema(channel(d, inp, kind), tau)[np.searchsorted(d["t"], g["time"].to_numpy())]
        vh.append(v[g["y"].to_numpy()])
        vl.append(v[~g["y"].to_numpy()])
    return float(np.median(np.concatenate(vh)) - np.median(np.concatenate(vl)))


def _one_shot(args):
    shot, times, sc = args
    d = load_all()[shot]
    isl = slice_index(d["t"], times)
    res = {}
    for inp, kind in CONFIGS:
        x = channel(d, inp, kind)
        pred, stats = [], []
        for tau, grp in itertools.groupby(grid_constants(inp, kind, sc), key=lambda c: c["tau"]):
            grp = list(grp)
            y = ema(x, tau)
            st = schmitt(y, np.array([g["c"] + g["h"] for g in grp]), np.array([g["c"] - g["h"] for g in grp]))
            pred.append(st[:, isl])
            stats.append(switch_stats(st, d["i0"]))
        res[(inp, kind)] = (np.concatenate(pred, 0), {k: np.concatenate([s[k] for s in stats]) for k in stats[0]})
    return shot, res


def run_grid():
    DET_DIR.mkdir(parents=True, exist_ok=True)
    df, shots = slice_table()
    load_all()
    sc = scales()
    jobs = [(s, df.loc[df["shot"] == s, "time"].to_numpy(dtype=float), sc) for s in shots]
    with Pool(8) as pool:
        out = dict(pool.imap_unordered(_one_shot, jobs, chunksize=2))
    grid = {}
    for cfg in CONFIGS:
        pred = np.concatenate([out[s][cfg][0] for s in shots], axis=1)  # (K, n_slices) in df order by shot
        stats = {k: np.stack([out[s][cfg][1][k] for s in shots], axis=1) for k in out[shots[0]][cfg][1]}
        grid[cfg] = dict(pred=pred, stats=stats, consts=grid_constants(cfg[0], cfg[1], sc))
    order = np.concatenate([df.index[df["shot"] == s].to_numpy() for s in shots])
    with open(DET_DIR / "grid.pkl", "wb") as f:
        pickle.dump(dict(grid=grid, order=order, shots=shots, scales=sc), f, protocol=4)
    print("grid done", {c: g["pred"].shape for c, g in grid.items()})


def load_grid():
    # grid.pkl is written by run_grid() above (trusted, local intermediate)
    with open(DET_DIR / "grid.pkl", "rb") as f:
        return pickle.load(f)


def bal_acc(pred, y):
    """pred (..., n) bool, y (n,) bool -> (BA, H recall, L recall)."""
    rh = pred[..., y].mean(-1) if y.any() else np.nan
    rl = (~pred[..., ~y]).mean(-1) if (~y).any() else np.nan
    return (rh + rl) / 2, rh, rl


def select(pred, y, nsw, tol=TOL):
    """Training rule: best balanced accuracy; within `tol` of it, fewest switches per shot."""
    ba = bal_acc(pred, y)[0]
    cand = np.where(ba >= ba.max() - tol)[0]
    sw = nsw[cand].mean(1)
    cand = cand[sw <= sw.min() + 1e-9]
    return int(cand[np.argmax(ba[cand])])


def shot_kind(df, shots):
    g = df.groupby("shot")["y"].agg(["min", "max"])
    return np.array([2 if g.loc[s, "min"] != g.loc[s, "max"] else int(g.loc[s, "max"]) for s in shots])


def folds(shots, kinds, rep):
    rng = np.random.default_rng(1000 + rep)
    f = np.zeros(len(shots), dtype=int)
    for k in np.unique(kinds):
        idx = rng.permutation(np.where(kinds == k)[0])
        f[idx] = (np.arange(len(idx)) + rng.integers(N_FOLD)) % N_FOLD
    return f


def cv_config(pred, st, y, shots, kinds, sidx):
    """Repeated shot-grouped CV of one detector config.

    Returns oof (N_REP, n_slices) predictions, pick (N_REP, n_shots) index of the constant set chosen
    on the training folds for each held-out shot, and the per-fold balanced accuracies.
    """
    oof = np.zeros((N_REP, len(y)), dtype=bool)
    pick = np.zeros((N_REP, len(shots)), dtype=int)
    fold_ba = []
    for r in range(N_REP):
        f = folds(shots, kinds, r)
        for k in range(N_FOLD):
            tr_s = f != k
            tr = tr_s[sidx]
            b = select(pred[:, tr], y[tr], st["n_switch"][:, tr_s])
            oof[r, ~tr] = pred[b, ~tr]
            pick[r, ~tr_s] = b
            fold_ba.append(bal_acc(pred[b, ~tr], y[~tr])[0])
    return oof, pick, fold_ba


def run_cv():
    G = load_grid()
    df, shots = slice_table()
    df = df.loc[G["order"]].reset_index(drop=True)
    y = df["y"].to_numpy()
    shots = np.array(G["shots"])
    sidx = np.searchsorted(shots, df["shot"].to_numpy())
    kinds = shot_kind(df, shots)
    rows, wave_rows, oof_all, final, picks = [], [], {}, {}, {}
    for cfg, g in G["grid"].items():
        pred, st, consts = g["pred"], g["stats"], g["consts"]
        name = f"{cfg[0]}-{cfg[1]}"
        oof, pick, fold_ba = cv_config(pred, st, y, shots, kinds, sidx)
        oof_all[name] = oof
        # out-of-fold constants per (repeat, shot), for the held-out timing (timing_cv.py)
        picks[name] = [[{k: float(v) for k, v in consts[i].items()} for i in row] for row in pick]
        ba, rh, rl = bal_acc(oof, y)
        bf = select(pred, y, st["n_switch"])  # constants tuned on all discharges
        final[name] = dict(consts[bf], train_ba=float(bal_acc(pred[bf], y)[0]))
        rows.append(dict(detector=name, ba=ba.mean(), ba_sd=ba.std(), fold_ba_sd=float(np.nanstd(fold_ba)),
                         h_recall=rh.mean(), l_recall=rl.mean(), n_err=(oof != y).sum(1).mean(),
                         resub_ba=final[name]["train_ba"]))
        # switches over the whole flat-top with the out-of-fold constants (all repeats pooled)
        ar = np.arange(len(shots))
        w = {k: np.stack([v[pick[r], ar] for r in range(N_REP)]) for k, v in st.items()}  # (rep, shot)
        wave_rows.append(dict(detector=name, switches_per_shot=w["n_switch"].mean(),
                              switches_median=float(np.median(w["n_switch"])),
                              chatter_per_shot=w["n_chatter"].mean(), frac_shots_chatter=(w["n_chatter"] > 0).mean()))
    res = pd.DataFrame(rows)
    wave = pd.DataFrame(wave_rows)
    res.to_csv(DET_DIR / "cv_slice_accuracy.csv", index=False, float_format="%.4f")
    wave.to_csv(DET_DIR / "waveform_stats.csv", index=False, float_format="%.4f")
    with open(DET_DIR / "constants.json", "w") as f:
        json.dump(dict(final=final, scales={f"{k[0]}-{k[1]}": v for k, v in G["scales"].items()}), f, indent=1)
    err = df[["shot", "time", "rightmode", "Ip", "Pabs", "ne", "wmhd", "diaop1a"]].copy()
    for name, oof in oof_all.items():
        err[name] = (oof != y).mean(0)
    err = err[(err[list(oof_all)] >= 0.5).any(axis=1)]
    err.to_csv(DET_DIR / "error_list.csv", index=False, float_format="%.3f")
    with open(DET_DIR / "oof.pkl", "wb") as f:
        pickle.dump(dict(oof=oof_all, df=df), f)
    with open(DET_DIR / "cv_picks.json", "w") as f:
        json.dump(dict(shots=[int(s) for s in shots], picks=picks), f)
    pd.set_option("display.width", 250)
    print(res.round(4).to_string())
    print(wave.round(3).to_string())
    print(json.dumps(final, indent=0))
    print(len(err), "slices wrong in >=50 % of repeats for at least one detector")


if __name__ == "__main__":
    {"grid": run_grid, "cv": run_cv}[sys.argv[1]]()
