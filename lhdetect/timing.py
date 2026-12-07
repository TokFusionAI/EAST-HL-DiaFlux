"""Matching of detector switches to the reference catalogue of transitions."""

import numpy as np

from .cache import reference_table

DETS = {"loop": "loop-A", "loop_ip": "loop-B", "wmhd": "wmhd-A", "ne": "ne-A"}  # short name -> detector
MATCH = (-0.3, 1.0)  # window (s) around the reference time in which a detector switch counts


def load_reference():
    """Reference catalogue; delays are measured from t_onset = t_first_step if present, else t_ref."""
    ref = reference_table()
    ref["t_onset"] = ref["t_first_step"].fillna(ref["t_ref"])
    return ref


def match_switches(sw, ev, window=MATCH):
    """Greedy one-to-one matching of detector switches to reference events of the same kind.

    sw: list of (time, kind); ev: reference rows of one shot. A switch matches an event if it lies in
    `window` (s) around t_onset; the closest unused switch is taken. Returns (t_det per event, used indices).
    """
    used, t_det = set(), []
    for _, e in ev.iterrows():
        cand = [(abs(ts - e["t_onset"]), j, ts) for j, (ts, k) in enumerate(sw)
                if k == e["kind"] and window[0] <= ts - e["t_onset"] <= window[1] and j not in used]
        if cand:
            _, j, ts = min(cand)
            used.add(j)
            t_det.append(ts)
        else:
            t_det.append(np.nan)
    return t_det, used


def time_shot(shot, ev, sw, det, window=MATCH):
    """Event rows and unmatched-switch rows of one detector in one shot."""
    t_det, used = match_switches(sw, ev, window)
    rows = [{"shot": shot, "det": det, "kind": e["kind"], "quality": e["quality"],
             "t_ref": e["t_ref"], "t_onset": e["t_onset"], "t_det": td}
            for (_, e), td in zip(ev.iterrows(), t_det)]
    extra = [{"shot": shot, "det": det, "t_det": ts, "kind": k} for j, (ts, k) in enumerate(sw) if j not in used]
    return rows, extra
