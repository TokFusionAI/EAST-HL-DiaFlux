"""Loop-independent reference detector for L-H / H-L transitions.

Only divertor D-alpha emission and line-averaged density are used to define
transition times; ECRH power and plasma current are used for bookkeeping
(flattop window, power-step flag for the grade).  The diamagnetic loop and the stored energy
are never read here.

Signature used
--------------
L->H : step DOWN of the D-alpha baseline together with an UPWARD break of the
       density slope.
H->L : step UP of the D-alpha baseline together with a DOWNWARD break of the
       density slope.
Requiring opposite signs rejects gas puffs (D-alpha and density rise together)
and pure recycling changes (D-alpha moves, density slope does not).

Algorithm (all on the 1 kHz cache grid)
---------------------------------------
1. Channel choice.  The lower-divertor channels DAL1..6 share one shape and
   differ by gain; the upper channels DAU4..6 likewise (DAU2/3 are dead at
   -10, DAU1 is too weak).  Per group the highest-gain channel that never
   saturates in the flattop is taken (DAL3 -> DAL2 -> DAL6 ..., DAU4 -> DAU5
   -> DAU6).  The detector is run on both representatives and each event
   keeps the channel on which the D-alpha step is larger.
2. ELM-robust baseline: rolling 25 % quantile of D-alpha over ENV_WIN, then
   natural log (steps become relative changes).
3. Step statistic D(t) = <x>[t+GAP, t+GAP+W] - <x>[t-GAP-W, t-GAP].
   Density break  B(t) = [n(t+WN) - 2 n(t) + n(t-WN)] / n(t).
   Forward density change F(t) = [n(t+WN) - n(t)] / n(t).
4. Candidates are local extrema of D with |D| > THR_DA (and above the shot's
   own robust noise of D) whose density break has the opposite sign and
   |B| > THR_NE, and after which the density really moves in that direction,
   |F| > THR_NE_FWD (both searched within +-NE_TOL of the D-alpha extremum).
   The forward condition matters for H->L: in these ECRH H-modes the D-alpha
   dip at the L-H transition recovers within 0.1-0.3 s while the density
   saturates, which mimics "D-alpha up + slope break down" although the
   plasma stays in H-mode; a real back-transition has a falling density.
4b. Density-led L->H candidates.  Many L-H transitions of this data set
   (typically at an ECRH power step, going into a high-density, high-recycling
   H-mode) show NO D-alpha drop; D-alpha even rises with the density, so it
   cannot be used as a veto either.  The only prompt signature is a density
   take-off, far larger than anything seen in the L-mode shots: a gain of
   more than TAKEOFF_DN (1e19 m^-3) within TAKEOFF_T that is still more than
   TAKEOFF_HOLD above the starting value 0.6 s and 1.0 s later (the hold
   rejects pellets / puffs, whose density decays again).  The event time is
   the slope-break time (maximum of B in the 0.25 s before the steepest
   rise), the channel is recorded as "NE" (line-averaged density), and the candidate is dropped
   when a D-alpha-led L->H lies within 150 ms.  These events rest on the
   density alone and are graded no better than B.
5. For D-alpha-led events the time t_ref is the mid-level crossing of the baseline between
   the pre and post plateaus; the 20-80 % transit gives a timing width.
6. Events are restricted to the Ip flattop (MARGIN_START after its start,
   MARGIN_END before its end, where heating is switched off and the discharge
   is terminated) and forced to alternate (LH, HL, LH ...); of consecutive
   same-kind candidates the stronger wins.
7. The plasma is assumed to be in L-mode at flattop start, so HL candidates
   before the first LH are discarded (they are density-ramp roll-overs).
   Shots that are really in H-mode at flattop start must be fixed by hand.
8. State excursions shorter than MIN_DWELL (an LH-HL or HL-LH pair) are not
   resolved as separate transitions: the pair is removed and the shot gets a
   dithering flag.
"""

import numpy as np
from scipy.ndimage import percentile_filter, uniform_filter1d

from .cache import load
from .config import FS, NE_KEY

LOWER = ["DAL3", "DAL2", "DAL6", "DAL1", "DAL4", "DAL5"]
UPPER = ["DAU4", "DAU5", "DAU6"]
SAT_LEVEL = 9.5  # digitiser clips at 10

ENV_WIN = 0.040  # s, rolling-quantile window of the D-alpha baseline
ENV_Q = 25
W = 0.100  # s, plateau window of the step statistic
GAP = 0.010  # s, guard gap either side of the tested time
WN = 0.150  # s, lever arm of the density-slope break
NE_TOL = 0.060  # s, tolerance when matching the density break to the D-alpha step
THR_DA = 0.15  # minimum |ln ratio| of D-alpha baseline (about 14 %)
THR_DA_SIG = 4.0  # ... and in units of the shot's robust sigma of D
NE = "NE"  # da_channel / refine basis label of density-timed events
NE_SIGNAL = NE_KEY  # line-averaged density used for them
THR_NE = 0.03  # minimum relative density-slope break
THR_NE_FWD = 0.03  # minimum relative density change over the following WN
TAKEOFF_T = 0.30  # s
TAKEOFF_DN = 0.60  # 1e19 m^-3 gained within TAKEOFF_T
TAKEOFF_HOLD = 0.80  # 1e19 m^-3 still gained after 0.6 s and 1.0 s
MIN_SEP = 0.120  # s, minimum separation of candidates
MIN_DWELL = 0.100  # s, shorter state excursions are treated as dithering
MARGIN_START = 0.10  # s after flattop start
MARGIN_END = 0.30  # s before flattop end
PSTEP_WIN = 0.150  # s
PSTEP_FRAC = 0.10


def _n(sec):
    return max(1, int(round(sec * FS)))


def fill_nan(x):
    x = np.asarray(x, dtype=np.float64).copy()
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return x
    idx = np.arange(len(x))
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


def flattop_window(d):
    """Flattop from the database, trimmed to where |Ip| stays within 5 % of its flattop median."""
    t = d["t"]
    fs, fe = d["meta"]["flat_top_start"], d["meta"]["flat_top_end"]
    ip = np.abs(fill_nan(d["LMSIP"]))
    m = (t >= fs) & (t <= fe)
    ref = np.median(ip[m])
    ok = m & (np.abs(ip - ref) < 0.05 * ref)
    if not ok.any():
        return fs, fe
    i = np.flatnonzero(ok)
    return float(t[i[0]]), float(t[i[-1]])


def pick_channels(d, win):
    """Highest-gain unsaturated, live channel of each divertor group."""
    t = d["t"]
    m = (t >= win[0]) & (t <= win[1])
    out = []
    for group in (LOWER, UPPER):
        for c in group:
            x = d[c][m]
            if not np.isfinite(x).any():
                continue
            if np.nanmax(x) > SAT_LEVEL or np.nanmedian(x) <= 0 or np.nanstd(x) < 1e-6:
                continue
            out.append(c)
            break
    return out


def baseline(x):
    """ELM-robust lower envelope of a D-alpha trace."""
    x = fill_nan(x)
    return percentile_filter(x, ENV_Q, size=_n(ENV_WIN), mode="nearest")


def step_stat(x):
    """Mean over [t+GAP, t+GAP+W] minus mean over [t-GAP-W, t-GAP]."""
    w, g = _n(W), _n(GAP)
    m = uniform_filter1d(x, w, mode="nearest")
    sh = g + w // 2
    post = np.roll(m, -sh)
    pre = np.roll(m, sh)
    out = post - pre
    out[: sh + w] = 0
    out[-(sh + w):] = 0
    return out


def ne_break(n):
    k = _n(WN)
    out = np.zeros_like(n)
    out[k:-k] = (n[2 * k:] - 2 * n[k:-k] + n[: -2 * k]) / np.maximum(n[k:-k], 0.1)
    return out


def ne_forward(n):
    k = _n(WN)
    out = np.zeros_like(n)
    out[:-k] = (n[k:] - n[:-k]) / np.maximum(n[:-k], 0.1)
    return out


def power_step(d, tref):
    """Relative ECRH power change within +-PSTEP_WIN of tref.

    The power trace is median-filtered over 50 ms first, so that the frequent
    few-ms gyrotron dropouts / digitiser spikes do not count as power steps.
    """
    t = d["t"]
    p = percentile_filter(fill_nan(d["sum_inject_PECRH"]), 50, size=_n(0.05), mode="nearest")
    m = (t >= tref - PSTEP_WIN) & (t <= tref + PSTEP_WIN)
    lo, hi = p[m].min(), p[m].max()
    return float((hi - lo) / max(hi, 1e3))


def _local_extrema(score, thr, sep):
    """Indices of peaks of score above thr, greedy by height with minimum separation."""
    idx = np.flatnonzero(score > thr)
    order = idx[np.argsort(score[idx])[::-1]]
    taken = []
    blocked = np.zeros(len(score), dtype=bool)
    for i in order:
        if blocked[i]:
            continue
        taken.append(i)
        blocked[max(0, i - sep): i + sep + 1] = True
    return sorted(taken)


def _mid_crossing(x, i):
    """Mid-level crossing of x nearest to index i, and its 20-80 % transit time.

    Levels are the medians of the plateau windows either side of i.  Taking the
    crossing nearest to the extremum of the step statistic (not the first or
    last one in the window) keeps the time on the leading edge when the step is
    a short dip that recovers, as at many L-H transitions here.
    """
    w, g = _n(W), _n(GAP)
    a, b = max(0, i - g - w), min(len(x), i + g + w)
    pre = np.median(x[a: max(a + 1, i - g)])
    post = np.median(x[min(b - 1, i + g): b])
    if post == pre:
        return i, 0.0, pre, post
    frac = (x[a:b] - pre) / (post - pre)
    k0 = i - a
    cross = np.flatnonzero((frac[1:] >= 0.5) & (frac[:-1] < 0.5)) + 1
    if len(cross) == 0:
        return i, 2 * g / FS, pre, post
    k = int(cross[np.argmin(np.abs(cross - k0))])
    lo = np.flatnonzero(frac[:k] < 0.2)
    hi = np.flatnonzero(frac[k:] >= 0.8)
    k20 = lo[-1] + 1 if len(lo) else 0
    k80 = k + hi[0] if len(hi) else len(frac) - 1
    return a + k, (k80 - k20) / FS, pre, post


def candidates(d, channel, win):
    """All LH/HL candidates on one channel inside the flattop window."""
    t = d["t"]
    x = np.log(np.maximum(baseline(d[channel]), 1e-4))
    n = uniform_filter1d(fill_nan(d[NE_SIGNAL]), _n(0.02), mode="nearest")
    D = step_stat(x)
    B = ne_break(n)
    F = ne_forward(n)
    inwin = (t >= win[0] + MARGIN_START) & (t <= win[1] - MARGIN_END)
    sig = 1.4826 * np.median(np.abs(D[inwin] - np.median(D[inwin])))
    thr = max(THR_DA, THR_DA_SIG * sig)
    tol = _n(NE_TOL)
    ev = []
    for kind, sgn in (("LH", -1.0), ("HL", 1.0)):
        score = np.where(inwin, sgn * D, 0.0)
        for i in _local_extrema(score, thr, _n(MIN_SEP)):
            a, b = max(0, i - tol), min(len(t), i + tol + 1)
            brk = (-sgn * B[a:b]).max()  # LH wants B>0, HL wants B<0
            fwd = (-sgn * F[a:b]).max()
            if brk < THR_NE or fwd < THR_NE_FWD:
                continue
            i50, width, pre, post = _mid_crossing(x, i)
            ev.append(
                dict(
                    t_ref=float(t[i50]),
                    kind=kind,
                    da_channel=channel,
                    da_step=float(D[i]),
                    ne_break=float(-sgn * brk),
                    ne_fwd=float(-sgn * fwd),
                    width=float(width),
                    score=float(abs(D[i]) / thr * min(brk / THR_NE, 5.0)),
                )
            )
    return sorted(ev, key=lambda e: e["t_ref"])


def ne_led_candidates(d, win):
    """Sustained density take-off L->H candidates (see module docstring, 4b)."""
    t = d["t"]
    n = uniform_filter1d(fill_nan(d[NE_SIGNAL]), _n(0.02), mode="nearest")
    B = ne_break(n)

    def gain(sec):
        k = _n(sec)
        g = np.zeros_like(n)
        g[:-k] = n[k:] - n[:-k]
        return g

    G = gain(TAKEOFF_T)
    ok = (G > TAKEOFF_DN) & (gain(0.6) > TAKEOFF_HOLD) & (gain(1.0) > TAKEOFF_HOLD)
    ok &= (t >= win[0] + MARGIN_START - TAKEOFF_T / 2) & (t <= win[1] - MARGIN_END)
    ev = []
    for i in _local_extrema(np.where(ok, G, 0.0), TAKEOFF_DN, _n(0.5)):
        a = max(0, i - _n(0.25))
        j = a + int(np.argmax(B[a: i + _n(0.05)]))
        if t[j] < win[0] + MARGIN_START:
            j = int(np.searchsorted(t, win[0] + MARGIN_START))
        ev.append(
            dict(
                t_ref=float(t[j]),
                kind="LH",
                da_channel=NE,
                da_step=np.nan,
                ne_break=float(B[j]),
                ne_fwd=float(G[i]),
                width=0.05,
                score=float(G[i] / TAKEOFF_DN) * 3.0,
            )
        )
    return ev


def _merge_channels(evs, tol=0.08):
    """Union of candidates over channels; coincident same-kind events keep the larger step."""
    evs = sorted(evs, key=lambda e: e["t_ref"])
    out = []
    for e in evs:
        if out and out[-1]["kind"] == e["kind"] and e["t_ref"] - out[-1]["t_ref"] < tol:
            if abs(e["da_step"]) > abs(out[-1]["da_step"]):
                out[-1] = e
        else:
            out.append(e)
    return out


def _alternate(evs):
    """Force LH/HL alternation: among consecutive same-kind events keep the highest score."""
    out = []
    for e in evs:
        if out and out[-1]["kind"] == e["kind"]:
            if e["score"] > out[-1]["score"]:
                out[-1] = e
        else:
            out.append(e)
    return out


def _collapse_short(evs):
    """Remove the closest adjacent pair while it is closer than MIN_DWELL. Returns (events, n_removed_pairs)."""
    evs = list(evs)
    removed = 0
    while len(evs) >= 2:
        gaps = [evs[i + 1]["t_ref"] - evs[i]["t_ref"] for i in range(len(evs) - 1)]
        i = int(np.argmin(gaps))
        if gaps[i] >= MIN_DWELL:
            break
        del evs[i: i + 2]
        removed += 1
    return evs, removed


def annotate(d, e):
    """Attach the power-step flag to an event dict (in place)."""
    e["at_power_step"] = bool(power_step(d, e["t_ref"]) > PSTEP_FRAC)
    return e


def detect(shot, d=None):
    """Automatic reference transitions of one shot. Returns (events, info)."""
    d = load(shot) if d is None else d
    win = flattop_window(d)
    chans = pick_channels(d, win)
    evs = []
    for c in chans:
        evs += candidates(d, c, win)
    evs = _merge_channels(evs)
    for e in ne_led_candidates(d, win):
        if not any(o["kind"] == "LH" and abs(o["t_ref"] - e["t_ref"]) < 0.15 for o in evs):
            evs.append(e)
    evs.sort(key=lambda e: e["t_ref"])
    n_raw = len(evs)
    while evs and evs[0]["kind"] == "HL":  # L-mode assumed at flattop start
        evs = evs[1:]
    evs, n_short = _collapse_short(_alternate(evs))
    for e in evs:
        e["shot"] = int(shot)
        annotate(d, e)
    info = dict(shot=int(shot), flat_start=win[0], flat_end=win[1], channels=chans, n_raw=n_raw, n_short_pairs=n_short)
    return evs, info


def spikiness(d, channel, t0, t1):
    """Median relative excess of the 95 % over the 25 % rolling quantile (ELM/dither activity)."""
    t = d["t"]
    m = (t >= t0) & (t <= t1)
    if m.sum() < 100:
        return np.nan
    x = fill_nan(d[channel])
    lo = percentile_filter(x, 25, size=_n(0.05), mode="nearest")[m]
    hi = percentile_filter(x, 95, size=_n(0.05), mode="nearest")[m]
    return float(np.median((hi - lo) / np.maximum(lo, 1e-4)))
