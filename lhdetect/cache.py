"""Build a per-shot 1 kHz waveform cache from the raw HDF5 database."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd

from .config import CACHE_DIR, CS, EXCLUDED_SHOTS, FS, LOOP, NE_KEY, PRE_WINDOW, RAW_DB, REF_DIR, SHEET_NAME, T0, T1, XLSX_PATH

GRID = np.arange(T0, T1, 1.0 / FS)
DA_CH = ["DAL1", "DAL2", "DAL3", "DAL4", "DAL5", "DAL6", "DAU4", "DAU5", "DAU6"]  # divertor D-alpha
PCS = [NE_KEY, "LMSIP", "PCRL01"] + CS  # density, plasma current (two sources), central-solenoid currents
EFIT = ["WMHD", "BCENTR", "CHISQ"]  # offline EFIT


def _read(h, key):
    if key not in h:
        return None, None
    ds = h[key]
    if not isinstance(ds, h5py.Dataset) or ds.shape is None or ds.ndim != 1 or ds.shape[0] < 2:
        return None, None
    tk = f"{key}_time" if f"{key}_time" in h else "time"
    if tk not in h or h[tk].shape is None or h[tk].shape[0] != ds.shape[0]:
        return None, None
    return np.asarray(h[tk][:], dtype=np.float64), np.asarray(ds[:], dtype=np.float64)


def _boxcar_to_grid(t, x):
    """Average samples into 1 ms bins centred on GRID (anti-aliased down-sampling)."""
    if t is None:
        return np.full(GRID.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(t) & np.isfinite(x)
    t, x = t[ok], x[ok]
    dt = np.median(np.diff(t)) if len(t) > 2 else 1.0
    if dt >= 0.9 / FS:  # already at or below grid rate -> linear interpolation
        out = np.interp(GRID, t, x, left=np.nan, right=np.nan)
        return out.astype(np.float32)
    idx = np.round((t - T0) * FS).astype(np.int64)
    m = (idx >= 0) & (idx < len(GRID))
    s = np.bincount(idx[m], weights=x[m], minlength=len(GRID))
    c = np.bincount(idx[m], minlength=len(GRID))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / c
    return out.astype(np.float32)


def build_one(shot):
    shot = int(shot)
    out = {"t": GRID.astype(np.float32)}
    meta = {"shot": shot}
    with h5py.File(RAW_DB / "DiaLoopsDiag" / f"{shot}.h5", "r") as h:
        t, x = _read(h, LOOP)
        out[LOOP] = _boxcar_to_grid(t, x)
        if t is not None:
            m = (t >= 2.0) & (t <= 9.0)  # native 10 kHz samples, for the noise estimate
            out["phi10k_t"] = t[m].astype(np.float32)
            out["phi10k"] = x[m].astype(np.float32)
            pm = (t >= PRE_WINDOW[0]) & (t <= PRE_WINDOW[1])
            meta["phi_pre"] = float(np.mean(x[pm])) if pm.any() else np.nan
    with h5py.File(RAW_DB / "Da" / f"{shot}.h5", "r") as h:
        for k in DA_CH:
            t, x = _read(h, k)
            out[k] = _boxcar_to_grid(t, x)
    with h5py.File(RAW_DB / "PCSEASTRaw" / f"{shot}.h5", "r") as h:
        for k in PCS:
            t, x = _read(h, k)
            out[k] = _boxcar_to_grid(t, x)
    with h5py.File(RAW_DB / "SubPCSEAST" / f"{shot}.h5", "r") as h:
        t, x = _read(h, "PFSWMHD")
        out["PFSWMHD"] = _boxcar_to_grid(t, x)
    with h5py.File(RAW_DB / "EAST2nd" / f"{shot}.h5", "r") as h:
        for k in ("sum_inject_PECRH", "sum_OHM"):
            t, x = _read(h, k)
            out[k] = _boxcar_to_grid(t, x)
        for k in ("flat_top_start", "flat_top_end"):
            meta[k] = float(np.ravel(h[k][()])[0]) if k in h else np.nan
    with h5py.File(RAW_DB / "EFIT" / f"{shot}.h5", "r") as h:
        te = None
        for tk in ("ATIME", "TIME", "time"):
            if tk in h and h[tk].shape is not None and h[tk].ndim == 1 and h[tk].shape[0] > 1:
                te = np.asarray(h[tk][:], dtype=np.float64)
                break
        if te is not None:
            out["efit_t"] = te.astype(np.float32)
            for k in EFIT:
                if k in h and h[k].shape is not None and h[k].shape == te.shape:
                    out[f"efit_{k}"] = np.asarray(h[k][:], dtype=np.float32)
    out["meta_keys"] = np.array(list(meta.keys()))
    out["meta_vals"] = np.array([meta[k] for k in meta], dtype=np.float64)
    np.savez_compressed(CACHE_DIR / f"{shot}.npz", **out)
    return shot


def load(shot):
    z = np.load(CACHE_DIR / f"{int(shot)}.npz")
    d = {k: z[k] for k in z.files if not k.startswith("meta_")}
    d["meta"] = dict(zip(z["meta_keys"].tolist(), z["meta_vals"].tolist()))
    return d


def dataset_shots(include_excluded=False):
    """Curated slices and discharge list, without config.EXCLUDED_SHOTS unless asked."""
    df = pd.read_excel(XLSX_PATH, sheet_name=SHEET_NAME)
    if not include_excluded:
        df = df[~df["shot"].astype(int).isin(EXCLUDED_SHOTS)].reset_index(drop=True)
    return df, sorted(int(s) for s in df["shot"].unique())


def reference_table(name="transitions.csv"):
    """Reviewed reference catalogue (or its shot summary), without config.EXCLUDED_SHOTS."""
    tab = pd.read_csv(REF_DIR / name)
    return tab[~tab["shot"].astype(int).isin(EXCLUDED_SHOTS)].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _, shots = dataset_shots()
    todo = [s for s in shots if args.force or not (CACHE_DIR / f"{s}.npz").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, s in enumerate(ex.map(build_one, todo)):
            if i % 25 == 0:
                print("cached", s, i + 1, "/", len(todo), flush=True)
    print("done", len(todo))


if __name__ == "__main__":
    main()
