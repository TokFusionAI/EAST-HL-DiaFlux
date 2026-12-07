"""Paired discharge bootstrap of the transition-detection differences between detectors.

    python -m lhdetect.timing_paired     # needs cv_picks.json, constants.json (detector_eval cv)

For each detector, per discharge: grade-A/B L-H catalogue events, those detected (switch within the matching
window), and unmatched L->H switches.  Held-out constants: every discharge runs with the constants chosen on
the training folds that excluded it, averaged over the 10 CV repeats; full-data constants for comparison.
The bootstrap resamples all discharges with replacement (multinomial weights, as uncertainty.ba_bootstrap),
and the same resamples are used for every detector, so differences are paired:

    detected fraction = sum_w(detected) / sum_w(events),   unmatched = sum_w(unmatched switches)

Output: <work dir>/synthesis/timing_paired_bootstrap.csv, copied to the tables folder by paper_tables.py.
"""

import numpy as np
import pandas as pd

from .cache import dataset_shots
from .config import TIMING_DIR
from .lowcurrent import run_all_constants
from .timing import DETS

N_BOOT = 10000
PAIRS = [("loop", "ne"), ("loop", "wmhd")]


def per_shot(ev, sw, shots, n_rep):
    """Arrays over `shots`: n events (A/B L-H), and per (constants, det) detected and unmatched L->H counts."""
    e = ev[(ev["kind"] == "LH") & ev["quality"].isin(["A", "B"])]
    n_ev = e[(e["constants"] == "full") & (e["det"] == "loop")].groupby("shot").size().reindex(shots, fill_value=0)
    out = {"n_events": n_ev.to_numpy(float)}
    for tag, norm in (("full", 1), ("heldout", n_rep)):
        for det in DETS:
            ee = e[(e["constants"] == tag) & (e["det"] == det)]
            out[(tag, det, "detected")] = (ee.groupby("shot")["t_det"].apply(lambda v: v.notna().sum())
                                           .reindex(shots, fill_value=0).to_numpy(float) / norm)
            u = sw[(sw["constants"] == tag) & (sw["det"] == det) & (sw["kind"] == "LH") & sw["unmatched"]]
            out[(tag, det, "unmatched")] = u.groupby("shot").size().reindex(shots, fill_value=0).to_numpy(float) / norm
    return out


def bootstrap(a, n_boot=N_BOOT, seed=0):
    ns = len(a["n_events"])
    w = np.random.default_rng(seed).multinomial(ns, np.full(ns, 1.0 / ns), size=n_boot).astype(float)
    nev = w @ a["n_events"]
    rows = []
    for tag in ("heldout", "full"):
        point, boot = {}, {}
        for det in DETS:
            point[(det, "frac")] = a[(tag, det, "detected")].sum() / a["n_events"].sum()
            boot[(det, "frac")] = (w @ a[(tag, det, "detected")]) / nev
            point[(det, "unm")] = a[(tag, det, "unmatched")].sum()
            boot[(det, "unm")] = w @ a[(tag, det, "unmatched")]
        for q, lab in (("frac", "detected fraction of A/B L-H events"), ("unm", "unmatched L->H switches")):
            for det in DETS:
                lo, hi = np.percentile(boot[(det, q)], [2.5, 97.5])
                rows.append(dict(constants=tag, quantity=lab, comparison=det, estimate=point[(det, q)], ci_lo=lo, ci_hi=hi))
            for x, y in PAIRS:
                lo, hi = np.percentile(boot[(x, q)] - boot[(y, q)], [2.5, 97.5])
                rows.append(dict(constants=tag, quantity=lab, comparison=f"{x} - {y}",
                                 estimate=point[(x, q)] - point[(y, q)], ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 30)
    _, shots = dataset_shots()
    ev, sw, _, n_rep = run_all_constants()
    res = bootstrap(per_shot(ev, sw, np.asarray(sorted(shots)), n_rep))
    TIMING_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(TIMING_DIR / "timing_paired_bootstrap.csv", index=False, float_format="%.5g")
    print(res.round(4).to_string())


if __name__ == "__main__":
    main()
