"""Build the reference transition catalogue: automatic detector + recorded manual review.

    python -m lhdetect.reference_build            # catalogue, shot summary, statistics
    python -m lhdetect.reference_build --out DIR  # rebuild into DIR, listing what needs review

Outputs go to <work dir>/reference/.

The recorded review (reference_edits.py) refers to automatic candidates by time.
If the candidates change (e.g. a different density signal), some edits may no
longer apply.  A "drop" whose target is gone counts as satisfied (logged).  The
rebuild "needs review" if any other edit fails, or if the final catalogue holds an
automatic event whose candidate is not in the reviewed candidate list
(<work dir>/reference/transitions_auto.csv, same kind within 0.1 s).  Without
--out, such a rebuild writes nothing, leaves the reviewed catalogue in place, names
the discharges to review and exits with status 3.  With --out, the rebuilt
catalogue (failing edits skipped) is written to DIR together with edit_log.csv and
needs_review.csv; the reviewed catalogue is never touched.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from . import reference as R
from .cache import dataset_shots, load
from .config import REF_DIR
from .reference_edits import EDITS

MATCH_TOL = 0.10  # s, tolerance when an edit refers to an automatic event by time
ELMY_THR = 0.35  # spikiness above which an H phase is flagged ELMy / dithering
COLS = ["shot", "t_ref", "kind", "quality", "source", "t_unc", "da_channel", "at_power_step", "note", "t_first_step"]


def auto_grade(e, others):
    """Default grade of an automatic event (overridden by the review where needed)."""
    if e["da_channel"] == R.NE:
        return "B", 0.05
    near = any(o is not e and abs(o["t_ref"] - e["t_ref"]) < 0.3 for o in others)
    if e["width"] <= 0.03 and abs(e["da_step"]) >= 0.3 and not e["at_power_step"] and not near:
        return "A", max(0.01, e["width"])
    return "B", max(0.03, e["width"])


def refine(d, t_guess, kind, basis, half=0.15):
    """Signal-defined time near a hand-picked guess.

    basis "DAxx": mid-level crossing of the strongest D-alpha baseline step of the
    right sign within +-half of the guess.  basis "NE": strongest density-slope
    break of the right sign.  basis "fixed": keep the guess (read off by eye).
    """
    t = d["t"]
    if basis == "fixed":
        return float(t_guess), 0.05
    m = (t >= t_guess - half) & (t <= t_guess + half)
    idx = np.flatnonzero(m)
    sgn = -1.0 if kind == "LH" else 1.0
    if basis == R.NE:
        n = uniform_filter1d(R.fill_nan(d[R.NE_SIGNAL]), R._n(0.02), mode="nearest")
        B = R.ne_break(n)
        return float(t[idx[np.argmax(-sgn * B[idx])]]), 0.05
    x = np.log(np.maximum(R.baseline(d[basis]), 1e-4))
    D = R.step_stat(x)
    i = idx[np.argmax(sgn * D[idx])]
    i50, width, _, _ = R._mid_crossing(x, i)
    return float(t[i50]), float(width)


class EditError(ValueError):
    """A recorded edit no longer matches the automatic candidates."""


def apply_edits(shot, d, evs, info, log=None, strict=True):
    """Apply the recorded review of one shot. Returns (events, shot-level dict).

    A "drop" whose target candidate no longer exists is treated as satisfied and
    logged.  Any other edit that does not apply raises EditError if `strict`;
    otherwise it is logged, skipped, and the remaining edits are applied.
    `log` collects dicts (shot, edit, status, message).
    """
    log = [] if log is None else log

    def fail(op, msg):
        if strict:
            raise EditError(msg)
        log.append(dict(shot=shot, edit=repr(op), status="failed", message=msg))

    for e in evs:
        e["source"] = "auto"
        e["quality"], e["t_unc"] = auto_grade(e, evs)
        e["note"] = "density take-off, no D-alpha drop" if e["da_channel"] == R.NE else ""
    meta = dict(init="L", flags=set(), note="")
    if info["n_short_pairs"]:
        meta["flags"].add("dithering")

    def find(tt):
        """Index of the automatic event within MATCH_TOL of tt, else None."""
        if not evs:
            return None
        j = int(np.argmin([abs(e["t_ref"] - tt) for e in evs]))
        return j if abs(evs[j]["t_ref"] - tt) <= MATCH_TOL else None

    for op in EDITS.get(shot, []):
        name = op[0]
        if name in ("grade", "move") and find(op[1]) is None:
            fail(op, f"{shot}: no automatic event within {MATCH_TOL} s of {op[1]}")
            continue
        if name == "drop":
            for tt in op[1:]:
                j = find(tt)
                if j is None:  # target gone: nothing to drop
                    log.append(dict(shot=shot, edit=repr(("drop", tt)), status="drop_satisfied",
                                    message=f"{shot}: no automatic event within {MATCH_TOL} s of {tt}"))
                else:
                    del evs[j]
        elif name == "grade":  # ("grade", t, quality[, note[, t_unc]])
            e = evs[find(op[1])]
            e["_reviewed"] = True
            e["quality"] = op[2]
            if len(op) > 3 and op[3]:
                e["note"] = (e["note"] + "; " if e["note"] else "") + op[3]
            if len(op) > 4:
                e["t_unc"] = op[4]
            elif op[2] == "C":
                e["t_unc"] = max(e["t_unc"], 0.1)
            elif op[2] == "B":
                e["t_unc"] = max(e["t_unc"], 0.03)
        elif name == "move":  # ("move", t_auto, t_guess, basis, quality, note[, half])
            e = evs[find(op[1])]
            e["t_ref"], w = refine(d, op[2], e["kind"], op[3], *(op[6:7]))
            e["da_channel"] = op[3] if op[3] != "fixed" else e["da_channel"]
            e["source"] = "auto-adjusted"
            e["quality"] = op[4]
            e["t_unc"] = {"A": max(0.01, w), "B": max(0.03, w), "C": max(0.1, w)}[op[4]]
            e["note"] = op[5] if len(op) > 5 else e["note"]
            R.annotate(d, e)
        elif name == "add":  # ("add", t_guess, kind, basis, quality, note)
            tt, w = refine(d, op[1], op[2], op[3])
            e = dict(shot=shot, t_ref=tt, kind=op[2], da_channel=op[3] if op[3] != "fixed" else "eye",
                     source="manual", quality=op[4], note=op[5] if len(op) > 5 else "",
                     t_unc={"A": max(0.01, w), "B": max(0.03, w), "C": max(0.1, w)}[op[4]])
            R.annotate(d, e)
            evs.append(e)
        elif name == "first_step":  # ("first_step", t_event, t_first): two-step H-L, see reference_edits
            j = int(np.argmin([abs(e["t_ref"] - op[1]) for e in evs]))
            evs[j]["t_first_step"] = op[2]
        elif name == "init":
            meta["init"] = op[1]
        elif name == "flag":
            meta["flags"].update(op[1:])
        elif name == "unflag":
            meta["flags"].difference_update(op[1:])
        elif name == "note":
            meta["note"] = op[1]
        else:
            raise ValueError(f"unknown edit {op}")  # a coding error, always fatal
    evs.sort(key=lambda e: e["t_ref"])
    state = meta["init"]
    for e in evs:  # the reviewed catalogue must alternate
        want = "LH" if state == "L" else "HL"
        if e["kind"] != want:
            fail(("sequence",), f"{shot}: sequence broken at {e['t_ref']:.3f} ({e['kind']} while in {state})")
            break
        state = "H" if state == "L" else "L"
    return evs, meta


def state_at(evs, init, tt):
    s = init
    for e in evs:
        if e["t_ref"] < tt:
            s = "H" if e["kind"] == "LH" else "L"
    return s


def summarise(shot, d, evs, meta, info, slices):
    t0, t1 = info["flat_start"], info["flat_end"]
    edges = [t0] + [e["t_ref"] for e in evs] + [t1]
    states, s = [], meta["init"]
    for a, b in zip(edges[:-1], edges[1:]):
        states.append((s, a, b))
        s = "H" if s == "L" else "L"
    flags = set(meta["flags"])
    ch = info["channels"][0] if info["channels"] else None
    spk = [R.spikiness(d, ch, a + 0.05, b - 0.05) for s_, a, b in states if s_ == "H" and b - a > 0.2] if ch else []
    spk = [x for x in spk if np.isfinite(x)]
    if spk and max(spk) > ELMY_THR:
        flags.add("ELMy")
    if meta["init"] == "H":
        flags.add("H_at_flattop_start")
    implied = "".join(state_at(evs, meta["init"], r.time) for r in slices.itertuples())
    labels = "".join(slices["rightmode"].tolist())
    conflicts = [f"{r.time:.1f}s label {r.rightmode} vs {state_at(evs, meta['init'], r.time)}"
                 for r in slices.itertuples() if state_at(evs, meta["init"], r.time) != r.rightmode]
    return dict(
        shot=shot,
        flat_start=round(t0, 3),
        flat_end=round(t1, 3),
        state_sequence=" ".join(f"{s_}[{a:.2f}-{b:.2f}]" for s_, a, b in states),
        n_transitions=len(evs),
        n_LH=sum(e["kind"] == "LH" for e in evs),
        n_HL=sum(e["kind"] == "HL" for e in evs),
        slice_times=" ".join(f"{x:.1f}" for x in slices["time"]),
        slice_labels=labels,
        implied_states=implied,
        consistent=labels == implied,
        conflicts="; ".join(conflicts),
        da_channels="/".join(info["channels"]),
        flags=",".join(sorted(flags)),
        reviewed=shot in EDITS,
        note=meta["note"],
    )


NEEDS_REVIEW = 3  # exit status of a rebuild that needs review


def unreviewed(tab, reviewed_auto):
    """Final automatic events whose candidate is not in the reviewed candidate list."""
    rows = []
    for r in tab[(tab["source"] == "auto") & ~tab["_reviewed"]].itertuples():
        a = reviewed_auto[(reviewed_auto["shot"] == r.shot) & (reviewed_auto["kind"] == r.kind)]
        if not len(a) or (a["t_ref"] - r.t_ref).abs().min() > MATCH_TOL:
            rows.append(dict(shot=r.shot, edit="", status="unreviewed_event",
                             message=f"{r.shot}: new automatic {r.kind} at {r.t_ref:.3f} ({r.quality}, {r.da_channel})"))
    return rows


def build():
    """Rebuild in memory with failing edits skipped. Returns tables plus the edit log."""
    df, shots = dataset_shots()
    events, auto_rows, summ, log = [], [], [], []
    for shot in shots:
        d = load(shot)
        evs, info = R.detect(shot, d)
        auto_rows += [dict(e) for e in evs]
        evs, meta = apply_edits(shot, d, evs, info, log=log, strict=False)
        events += evs
        summ.append(summarise(shot, d, evs, meta, info, df[df["shot"] == shot].sort_values("time")))
    tab = pd.DataFrame(events)
    tab["shot"] = tab["shot"].astype(int)
    if "t_first_step" not in tab:
        tab["t_first_step"] = np.nan
    for c in ("t_ref", "t_unc"):
        tab[c] = tab[c].round(3)
    tab["_reviewed"] = tab["_reviewed"].eq(True) if "_reviewed" in tab else False
    auto = pd.DataFrame(auto_rows)
    reviewed = REF_DIR / "transitions_auto.csv"
    extra = unreviewed(tab, pd.read_csv(reviewed)) if reviewed.is_file() else []
    tab = tab.sort_values(["shot", "t_ref"])[COLS]
    summ = pd.DataFrame(summ)
    log = pd.DataFrame(log + extra, columns=["shot", "edit", "status", "message"])
    return tab, auto, summ, statistics(tab, summ), log


def write(out, tab, auto, summ, stats, log):
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "transitions.csv", index=False)
    auto.round(4).to_csv(out / "transitions_auto.csv", index=False)
    summ.to_csv(out / "shot_summary.csv", index=False)
    (out / "statistics.json").write_text(json.dumps(stats, indent=1))
    log.to_csv(out / "edit_log.csv", index=False)
    log[log["status"] != "drop_satisfied"].to_csv(out / "needs_review.csv", index=False)


def statistics(tab, summ):
    st = {}
    st["n_shots"] = int(len(summ))
    st["n_events"] = int(len(tab))
    st["by_kind_quality"] = {f"{k}_{q}": int(n) for (k, q), n in tab.groupby(["kind", "quality"]).size().items()}
    st["by_kind_source"] = {f"{k}_{s}": int(n) for (k, s), n in tab.groupby(["kind", "source"]).size().items()}
    st["shots_with_transitions"] = int((summ["n_transitions"] > 0).sum())
    n_sl = int(summ["slice_labels"].str.len().sum())
    n_bad = int(sum(a != b for l, i in zip(summ["slice_labels"], summ["implied_states"]) for a, b in zip(l, i)))
    st["slices_total"] = n_sl
    st["slices_conflicting"] = n_bad
    st["shots_conflicting"] = {int(r.shot): r.conflicts for r in summ[~summ["consistent"]].itertuples()}
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, help="write the rebuilt catalogue here (never to the reviewed reference/)")
    a = ap.parse_args()
    tab, auto, summ, stats, log = build()
    need = log[log["status"] != "drop_satisfied"]
    for r in log.itertuples():
        print(f"[{r.status}] {r.message}")
    if a.out is not None:
        if a.out.resolve() == REF_DIR.resolve():
            sys.exit("--out must differ from the reviewed catalogue folder " + str(REF_DIR))
        write(a.out, tab, auto, summ, stats, log)
        print(json.dumps(stats, indent=1))
        print(f"rebuilt catalogue in {a.out}; {len(need)} items need review in "
              f"{need['shot'].nunique()} discharges: {sorted(need['shot'].unique().tolist())}")
        return
    if len(need):
        print(f"\nReference catalogue NOT rebuilt: {len(need)} items need review in "
              f"{need['shot'].nunique()} discharges: {sorted(need['shot'].unique().tolist())}.\n"
              f"{REF_DIR / 'transitions.csv'} (reviewed) is left unchanged and stays in use; downstream stages drop config.EXCLUDED_SHOTS.\n"
              f"Run with --out DIR for the rebuilt catalogue and the full list (needs_review.csv).", file=sys.stderr)
        sys.exit(NEEDS_REVIEW)
    write(REF_DIR, tab, auto, summ, stats, log)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
