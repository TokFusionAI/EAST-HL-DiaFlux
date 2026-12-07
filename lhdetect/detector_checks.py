"""Checks of the loop detector with the constants tuned on all discharges.

    python -m lhdetect.detector_checks        # needs constants.json from detector_eval cv

1. Threshold scan: balanced accuracy at the labelled slices against a shift of both thresholds, in units
   of the L-H separation.  These are resubstitution values; only their change with the shift is meaningful.
2. Half-excursion timing: when the loop flux and the real-time EFIT stored energy reach half of their own
   L->H excursion, and their 10-90 % rise times.  A property of the signals, not of a detector.
3. False-alarm audit: every interval in which the loop detector declares H-mode in a discharge whose
   labelled slices are all L-mode, set against the L-H events of the reference catalogue.
"""

import json

import numpy as np
import pandas as pd

from .cache import reference_table
from .config import DET_DIR
from .detector import channel, detect, ema, slice_index, strip, switches
from .detector_eval import bal_acc, load_all, separation, slice_table
from .timing import MATCH


def final_constants():
    return {k: strip(v) for k, v in json.loads((DET_DIR / "constants.json").read_text())["final"].items()}


def predict(name, const, df):
    """Detector state at every labelled slice."""
    inp, kind = name.split("-")
    data = load_all()
    out = np.zeros(len(df), dtype=bool)
    for shot, g in df.groupby("shot"):
        d = data[shot]
        _, st = detect(d, inp, kind, const)
        out[g.index.to_numpy()] = st[slice_index(d["t"], g["time"])]
    return out


def threshold_scan(df, consts, name="loop-A"):
    c0 = consts[name]
    sep = separation(name, c0["tau"])
    y = df["y"].to_numpy()
    fr = np.linspace(-0.6, 0.6, 25)
    ba = [bal_acc(predict(name, dict(c0, c=c0["c"] + f * sep), df), y)[0] for f in fr]
    return pd.DataFrame({"frac": fr, name: ba})


def zero_phase(x, tau):
    """Acausal reference: forward-backward single pole (no phase lag)."""
    return ema(ema(x, tau)[::-1], tau)[::-1]


def half_excursion(consts):
    """One row per switch of the loop detector: half-excursion times and 10-90 % rise times of both signals.

    Uses acausal 10 ms zero-phase smoothing and the levels 0.4-0.8 s before and after the switch.
    """
    data = load_all()
    sep = {n: separation(n, consts[n]["tau"]) for n in ("loop-A", "wmhd-A")}
    rows = []
    for shot, d in data.items():
        t = d["t"]
        _, st = detect(d, "loop", "A", consts["loop-A"])
        for a, k in switches(t, st, d["i0"]):
            if a - 0.8 < t[0] or a + 0.8 > t[-1]:
                continue
            sgn = 1.0 if k == "LH" else -1.0
            r = dict(shot=shot, t_loop=a, kind=k)
            for inp in ("loop", "wmhd"):
                x = zero_phase(channel(d, inp, "A"), 0.01)
                pre = np.nanmedian(x[(t > a - 0.8) & (t < a - 0.4)])
                post = np.nanmedian(x[(t > a + 0.4) & (t < a + 0.8)])
                w = (t > a - 0.4) & (t < a + 0.4)
                r[f"half_{inp}"] = r[f"rise_{inp}"] = np.nan
                if not np.isfinite(pre + post) or sgn * (post - pre) < 0.3 * sep[f"{inp}-A"]:
                    continue
                hit = [np.flatnonzero(sgn * (x[w] - (pre + f * (post - pre))) > 0) for f in (0.1, 0.5, 0.9)]
                if len(hit[1]):
                    r[f"half_{inp}"] = t[w][hit[1][0]]
                if len(hit[0]) and len(hit[2]):
                    r[f"rise_{inp}"] = t[w][hit[2][0]] - t[w][hit[0][0]]
            r["half_loop_minus_wmhd"] = r["half_loop"] - r["half_wmhd"]
            rows.append(r)
    return pd.DataFrame(rows)


def false_alarm_audit(df, consts):
    data = load_all()
    ref = reference_table()
    ref = ref[ref["kind"] == "LH"]
    rows = []
    for shot, g in df.groupby("shot"):
        if g["y"].any():
            continue
        d = data[shot]
        t, i0 = d["t"], d["i0"]
        s = detect(d, "loop", "A", consts["loop-A"])[1].copy()
        s[:i0] = False
        e = np.flatnonzero(np.diff(np.r_[0, s.astype(int), 0]))
        ev = ref[ref["shot"] == shot]
        for a, b in zip(e[::2], e[1::2]):
            r = dict(shot=shot, t_on=t[a], t_off=t[b - 1], dur=(b - a) * 1e-3, ip=float(np.mean(d["ip"][a:b])),
                     nearest_LH_t_ref=np.nan, nearest_LH_quality="", t_on_minus_t_ref=np.nan)
            dt = t[a] - ev["t_ref"].to_numpy()
            if len(ev):
                k = int(np.argmin(np.abs(dt)))
                r.update(nearest_LH_t_ref=ev["t_ref"].iloc[k], nearest_LH_quality=ev["quality"].iloc[k], t_on_minus_t_ref=dt[k])
            r["follows_catalogue_LH"] = bool(((dt >= MATCH[0]) & (dt <= MATCH[1])).any())
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 40)
    df, _ = slice_table()
    consts = final_constants()
    scan = threshold_scan(df, consts)
    scan.to_csv(DET_DIR / "threshold_scan.csv", index=False, float_format="%.4f")
    print(scan.round(4).to_string())
    he = half_excursion(consts)
    he.to_csv(DET_DIR / "half_excursion.csv", index=False, float_format="%.4f")
    print(he.groupby("kind")[["half_loop_minus_wmhd", "rise_loop", "rise_wmhd"]].describe(percentiles=[0.5]).T.round(3).to_string())
    fa = false_alarm_audit(df, consts)
    fa.to_csv(DET_DIR / "false_alarm_audit.csv", index=False, float_format="%.3f")
    print("loop H intervals in all-L discharges:", len(fa), "in", fa["shot"].nunique(), "of",
          int((~df.groupby("shot")["y"].any()).sum()), "discharges")
    print(fa.round(3).to_string())


if __name__ == "__main__":
    main()
