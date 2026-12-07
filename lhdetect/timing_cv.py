"""Held-out detector timing against the reference catalogue (grade A and B events).

    python -m lhdetect.timing_cv      # needs cv_picks.json and constants.json (detector_eval cv)

1. Detected fraction, delay and unmatched switches with OUT-OF-FOLD constants: every discharge is run
   with the constants selected on the training folds that excluded it (10 repeats of 5 folds), and with
   the constants tuned on all discharges for comparison.
2. Operating curves: tau and hysteresis fixed at the tuned values, threshold centre scanned; median
   delay against unmatched L->H switches, for the loop and real-time EFIT detectors.
"""

import json

import numpy as np
import pandas as pd

from .config import DET_DIR, TIMING_DIR
from .detector import channel, detect, ema, schmitt, slice_index, strip, switches
from .detector_eval import load_all, separation, slice_table
from .timing import DETS, load_reference, time_shot

SCAN = np.round(np.linspace(-0.6, 0.6, 49), 4)  # threshold-centre offset in units of the L-H separation
N_BOOT = 2000


def timing_table(const_fn):
    """Run the detectors on all flat-tops; const_fn(det_name, shot) -> constants. Returns (events, unmatched)."""
    data = load_all()
    ref = load_reference()
    rows, extra = [], []
    for shot, d in data.items():
        ev = ref[ref["shot"] == shot]
        for det, name in DETS.items():
            inp, kind = name.split("-")
            _, st = detect(d, inp, kind, const_fn(name, shot))
            r, x = time_shot(shot, ev, switches(d["t"], st, d["i0"]), det)
            rows += r
            extra += x
    tim = pd.DataFrame(rows)
    tim["delay"] = tim["t_det"] - tim["t_onset"]
    ext = pd.DataFrame(extra, columns=["shot", "det", "t_det", "kind"])
    return tim, ext


def summarise(tim, ext, kind="LH"):
    """Per detector: n_ref, detected, fraction, delay quartiles (ms), unmatched switches of `kind`."""
    g = tim[(tim["kind"] == kind) & tim["quality"].isin(["A", "B"])]
    out = []
    for det, gg in g.groupby("det", sort=False):
        dl = gg["delay"].dropna() * 1e3
        q = dl.quantile([0.25, 0.5, 0.75]).to_numpy() if len(dl) else [np.nan] * 3
        out.append(dict(det=det, kind=kind, n_ref=len(gg), n_detected=len(dl),
                        detected_frac=len(dl) / len(gg), delay_q25_ms=q[0], delay_med_ms=q[1], delay_q75_ms=q[2],
                        n_unmatched=int(((ext["det"] == det) & (ext["kind"] == kind)).sum())))
    return pd.DataFrame(out)


def boot_ci(tim, det, kind="LH", n=N_BOOT, seed=0):
    """Discharge bootstrap 95% CI of detected fraction and median delay (events pooled over repeats)."""
    g = tim[(tim["det"] == det) & (tim["kind"] == kind) & tim["quality"].isin(["A", "B"])]
    shots = g["shot"].unique()
    by = {s: gg["delay"].to_numpy() for s, gg in g.groupby("shot")}
    rng = np.random.default_rng(seed)
    fr, md = [], []
    for _ in range(n):
        v = np.concatenate([by[s] for s in rng.choice(shots, len(shots))])
        ok = np.isfinite(v)
        fr.append(ok.mean())
        md.append(np.median(v[ok]) * 1e3)
    return np.percentile(fr, [2.5, 97.5]), np.percentile(md, [2.5, 97.5])


def held_out():
    cp = json.loads((DET_DIR / "cv_picks.json").read_text())
    sidx = {s: i for i, s in enumerate(cp["shots"])}
    n_rep = len(next(iter(cp["picks"].values())))
    final = json.loads((DET_DIR / "constants.json").read_text())["final"]
    tims, sums = [], []
    for r in range(n_rep):
        tim, ext = timing_table(lambda name, shot, r=r: strip(cp["picks"][name][r][sidx[shot]]))
        tim["rep"] = r
        tims.append(tim)
        for kind in ("LH", "HL"):
            s = summarise(tim, ext, kind)
            s["rep"] = r
            sums.append(s)
    tim_oof = pd.concat(tims, ignore_index=True)
    per_rep = pd.concat(sums, ignore_index=True)
    tim_f, ext_f = timing_table(lambda name, shot: strip(final[name]))
    rows = []
    for kind in ("LH", "HL"):
        sf = summarise(tim_f, ext_f, kind).set_index("det")
        for det in DETS:
            pr = per_rep[(per_rep["det"] == det) & (per_rep["kind"] == kind)]
            row = dict(det=det, kind=kind, n_ref=int(pr["n_ref"].iloc[0]),
                       full_detected=int(sf.loc[det, "n_detected"]), full_frac=sf.loc[det, "detected_frac"],
                       full_delay_med_ms=sf.loc[det, "delay_med_ms"], full_unmatched=int(sf.loc[det, "n_unmatched"]),
                       oof_detected_mean=pr["n_detected"].mean(), oof_detected_min=pr["n_detected"].min(),
                       oof_detected_max=pr["n_detected"].max(), oof_frac_mean=pr["detected_frac"].mean(),
                       oof_delay_med_mean_ms=pr["delay_med_ms"].mean(), oof_delay_med_min_ms=pr["delay_med_ms"].min(),
                       oof_delay_med_max_ms=pr["delay_med_ms"].max(),
                       oof_unmatched_mean=pr["n_unmatched"].mean(), oof_unmatched_min=pr["n_unmatched"].min(),
                       oof_unmatched_max=pr["n_unmatched"].max())
            if kind == "LH":
                (f0, f1), (m0, m1) = boot_ci(tim_oof, det)
                row.update(oof_frac_ci_lo=f0, oof_frac_ci_hi=f1, oof_delay_ci_lo_ms=m0, oof_delay_ci_hi_ms=m1)
            rows.append(row)
    return pd.DataFrame(rows), per_rep


def operating_curve(names=("loop-A", "wmhd-A")):
    """Scan the threshold centre with tau and h fixed at their tuned values."""
    final = json.loads((DET_DIR / "constants.json").read_text())["final"]
    data = load_all()
    ref = load_reference()
    df, _ = slice_table()
    y = df["y"].to_numpy()
    rows = []
    for name in names:
        c0 = strip(final[name])
        sep = separation(name, c0["tau"])
        inp, kind = name.split("-")
        ys = {s: ema(channel(d, inp, kind), c0["tau"]) for s, d in data.items()}
        for f in SCAN:
            c = c0["c"] + f * sep
            tr, ex = [], []
            pred = np.zeros(len(df), dtype=bool)
            for shot, d in data.items():
                st = schmitt(ys[shot], c + c0["h"], c - c0["h"])[0]
                r, x = time_shot(shot, ref[ref["shot"] == shot], switches(d["t"], st, d["i0"]), name)
                tr += r
                ex += x
                g = df[df["shot"] == shot]
                pred[g.index.to_numpy()] = st[slice_index(d["t"], g["time"])]
            tim = pd.DataFrame(tr)
            tim["delay"] = tim["t_det"] - tim["t_onset"]
            ext = pd.DataFrame(ex, columns=["shot", "det", "t_det", "kind"])
            s = summarise(tim, ext).iloc[0].to_dict()
            rows.append(dict(detector=name, offset_frac=float(f), c=c, h=c0["h"], tau=c0["tau"], sep=sep,
                             n_ref=s["n_ref"], n_detected=s["n_detected"], missed_frac=1 - s["detected_frac"],
                             delay_med_ms=s["delay_med_ms"], n_unmatched_LH=s["n_unmatched"],
                             ba_slices=0.5 * (pred[y].mean() + (~pred[~y]).mean()), tuned=bool(abs(f) < 1e-9)))
    return pd.DataFrame(rows)


def matched(curve, names=("loop-A", "wmhd-A"), levels=(5, 7, 10, 15, 20)):
    """Lowest median delay of each detector among scan points with <= n unmatched L->H switches."""
    rows = []
    for n in levels:
        r = {"max_unmatched_LH": n}
        for name in names:
            g = curve[(curve["detector"] == name) & (curve["n_unmatched_LH"] <= n)]
            if len(g):
                k = g["delay_med_ms"].idxmin()
                r[f"{name}|delay_med_ms"] = g.loc[k, "delay_med_ms"]
                r[f"{name}|missed_frac"] = g.loc[k, "missed_frac"]
                r[f"{name}|n_unmatched"] = g.loc[k, "n_unmatched_LH"]
                r[f"{name}|offset_frac"] = g.loc[k, "offset_frac"]
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 40)
    TIMING_DIR.mkdir(parents=True, exist_ok=True)
    res, per_rep = held_out()
    res.to_csv(TIMING_DIR / "timing_heldout_summary.csv", index=False, float_format="%.4f")
    per_rep.to_csv(TIMING_DIR / "timing_heldout_per_repeat.csv", index=False, float_format="%.4f")
    print(res.round(3).T.to_string())
    cur = operating_curve()
    cur.to_csv(TIMING_DIR / "operating_curve.csv", index=False, float_format="%.5f")
    m = matched(cur)
    m.to_csv(TIMING_DIR / "operating_matched.csv", index=False, float_format="%.4f")
    print(cur.round(3).to_string())
    print(m.round(3).to_string())


if __name__ == "__main__":
    main()
