"""Causal L/H confinement-state detector running on continuous flat-top waveforms.

    input -> single-pole low-pass (tau) -> two-threshold comparator at c +/- h      (3 constants)

All inputs are oriented so that H-mode corresponds to HIGH values.  Kind "A" uses the input as it is,
kind "B" multiplies it by (0.4 MA / I_p)^n first.
"""

import numpy as np
from scipy.signal import lfilter

from .cache import load
from .config import LOOP, NE_KEY

DT = 1e-3  # analysis grid (s)
WARMUP = 0.3  # filter warm-up before the flat-top start (s)
IP0 = 0.4  # reference plasma current (MA)
CHATTER = 0.1  # switch pairs closer than this are "chatter" (s)

# input name -> (cache key, scale, sign making H high, I_p exponent for kind B)
INPUTS = {
    "loop": (LOOP, 1e3, -1.0, 2.0),  # Phi_sub (mWb)
    "loop_raw": (LOOP, 1e3, -1.0, 2.0),  # no pre-breakdown subtraction
    "wmhd": ("PFSWMHD", 1e-3, 1.0, 2.0),  # real-time EFIT stored energy (kJ)
    "ne": (NE_KEY, 1.0, 1.0, 1.0),  # line-averaged density (1e19 m^-3)
}


def strip(c):
    """Detector constants without the bookkeeping entry of constants.json."""
    return {k: v for k, v in c.items() if k != "train_ba"}


def _ffill(x):
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    if not ok.any():
        return np.full_like(x, np.nan)
    idx = np.where(ok, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    y = x[idx]
    y[: np.argmax(ok)] = x[np.argmax(ok)]
    return y


def ema(x, tau, dt=DT):
    """Causal single-pole low-pass; ramp delay = tau, 63 % step response at tau."""
    x = _ffill(x)
    if tau <= 0:
        return x
    a = 1.0 - np.exp(-dt / tau)
    y, _ = lfilter([a], [1.0, a - 1.0], x, zi=[(1.0 - a) * x[0]])
    return y


def schmitt(x, hi, lo):
    """Vectorised hysteresis comparator. x (T,), hi/lo (K,) -> bool state (K, T); starts in L."""
    hi = np.atleast_1d(hi)[:, None]
    lo = np.atleast_1d(lo)[:, None]
    ar = np.arange(len(x), dtype=np.int32)[None, :]
    up = np.where(x[None, :] > hi, ar, -1)
    dn = np.where(x[None, :] < lo, ar, -1)
    np.maximum.accumulate(up, axis=1, out=up)
    np.maximum.accumulate(dn, axis=1, out=dn)
    return up > dn


def prep_shot(shot, t_last=None):
    """Flat-top signals of one discharge on the 1 kHz grid (i0 = index of the flat-top start)."""
    d = load(shot)
    m = d["meta"]
    t = d["t"].astype(np.float64)
    t0, t1 = m["flat_top_start"], m["flat_top_end"]
    if t_last is not None:
        t1 = max(t1, t_last + 0.002)
    w = (t >= t0 - WARMUP) & (t <= t1)
    out = {"shot": int(shot), "t": t[w], "i0": int(np.searchsorted(t[w], t0)), "phi_pre": m["phi_pre"] * 1e3}
    for name, (key, scale, _, _) in INPUTS.items():
        out[name] = d[key][w].astype(np.float64) * scale
    out["loop"] = out["loop"] - out["phi_pre"]
    out["ip"] = _ffill(d["LMSIP"][w].astype(np.float64) * 1e-6)
    return out


def channel(d, inp, kind):
    """Oriented (H high) detector input for one shot."""
    _, _, sign, ipexp = INPUTS[inp]
    x = sign * d[inp]
    if kind == "B":
        x = x * (IP0 / np.clip(d["ip"], 0.05, None)) ** ipexp
    return x


def detect(d, inp, kind, const, x=None):
    """Run one detector with explicit constants; returns (filtered input, bool state)."""
    x = channel(d, inp, kind) if x is None else x
    y = ema(x, const["tau"])
    return y, schmitt(y, const["c"] + const["h"], const["c"] - const["h"])[0]


def switches(t, state, i0):
    """[(time, "LH" | "HL")] of the state changes inside the flat-top."""
    s = state[i0:].astype(int)
    idx = np.flatnonzero(np.diff(s)) + 1
    return [(float(t[i0 + i]), "LH" if s[i] == 1 else "HL") for i in idx]


def slice_index(t, times):
    """Index of the last grid sample at or before each labelled slice time."""
    return np.clip(np.searchsorted(t, np.asarray(times, float) + 1e-9, side="right") - 1, 0, len(t) - 1)


def switch_stats(state, i0, dt=DT):
    """Number of switches and of chatter switches inside the flat-top for a (K, T) state matrix."""
    s = state[:, i0:]
    sw = s[:, 1:] != s[:, :-1]
    ar = np.arange(1, s.shape[1], dtype=np.int32)[None, :]
    last = np.where(sw, ar, -(10**6))
    np.maximum.accumulate(last, axis=1, out=last)
    prev = np.concatenate([np.full((s.shape[0], 1), -(10**6), dtype=np.int32), last[:, :-1]], axis=1)
    chat = sw & ((ar - prev) < int(round(CHATTER / dt)))
    return {"n_switch": sw.sum(1), "n_chatter": chat.sum(1)}
