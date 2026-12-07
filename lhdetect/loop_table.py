"""Point table for the loop calibration: one row per offline-EFIT time point (0.3 s to the end of the cache)."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .cache import dataset_shots, load
from .config import CS, LOOP, LOOP_DIR, PRE_WINDOW

TABLE = LOOP_DIR / "points.csv.gz"
HALF = 0.010  # +-10 ms averaging window around each EFIT time (s)
EFIT_KEYS = ["WMHD", "BCENTR", "CHISQ"]
FAST = ["LMSIP", "PFSWMHD"]


def pre_mean(d, key):
    """Pre-breakdown mean of a 1 kHz channel (same window as meta['phi_pre'])."""
    t = d["t"]
    m = (t >= PRE_WINDOW[0]) & (t <= PRE_WINDOW[1])
    return float(np.nanmean(d[key][m]))


def shot_rows(shot):
    d = load(shot)
    if "efit_t" not in d or "efit_WMHD" not in d:
        return None
    t = d["t"].astype(np.float64)
    te = d["efit_t"].astype(np.float64)
    meta = d["meta"]
    keep = (te >= 0.3) & (te <= t[-1] - HALF)
    te = te[keep]
    if len(te) == 0:
        return None
    lo = np.searchsorted(t, te - HALF)
    hi = np.searchsorted(t, te + HALF)

    def win(key):
        c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(d[key].astype(np.float64)))])
        n = np.concatenate([[0.0], np.cumsum(np.isfinite(d[key]))])
        with np.errstate(invalid="ignore", divide="ignore"):
            return (c[hi] - c[lo]) / (n[hi] - n[lo])

    out = {"shot": np.full(len(te), int(shot)), "time": te,
           "flat": (te >= meta["flat_top_start"]) & (te <= meta["flat_top_end"])}
    out[LOOP] = win(LOOP) - meta["phi_pre"]  # baseline-subtracted
    out[f"{LOOP}_pre"] = meta["phi_pre"]
    for k in CS:
        out[k] = win(k)
        out[f"{k}_pre"] = pre_mean(d, k)
    for k in FAST:
        out[k] = win(k)
    for k in EFIT_KEYS:
        out[f"efit_{k}"] = d[f"efit_{k}"][keep].astype(np.float64) if f"efit_{k}" in d else np.nan
    return pd.DataFrame(out)


def build(workers=6):
    _, shots = dataset_shots()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = [p for p in ex.map(shot_rows, shots) if p is not None]
    tab = pd.concat(parts, ignore_index=True)
    LOOP_DIR.mkdir(parents=True, exist_ok=True)
    tab.to_csv(TABLE, index=False, float_format="%.9g")
    return tab


def load_table():
    return pd.read_csv(TABLE) if TABLE.is_file() else build()


if __name__ == "__main__":
    tab = build()
    print(tab.shape, tab["shot"].nunique())
