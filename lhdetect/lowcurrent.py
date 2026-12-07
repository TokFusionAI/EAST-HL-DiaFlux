"""Plasma-current dependence of the detectors: per-current strata and the low-current discharges.

    python -m lhdetect.lowcurrent     # needs oof.pkl, cv_picks.json, constants.json (detector_eval cv)

1. Per-current strata (labelled-slice I_p < 0.38, 0.38-0.42, >= 0.42 MA; a discharge belongs to the stratum
   of the median I_p of its labelled slices): discharges, slices, held-out slice recall, L-H catalogue
   detection and unmatched L->H switches, with held-out (10 x 5-fold out-of-fold) and full-data constants.
2. Each discharge of the lowest stratum: I_p over the analysed window, slice-by-slice correctness,
   every L->H switch, catalogue matching, and the stored energy before and after the ECRH switch-on.

Outputs go to <work dir>/synthesis/current_*.csv; lhdetect.paper_tables copies them to the tables folder.
"""

import json
import pickle

import numpy as np
import pandas as pd

from .cache import load
from .config import DET_DIR, TIMING_DIR
from .detector import detect, slice_index, strip, switches
from .detector_eval import load_all, slice_table
from .timing import DETS, load_reference, time_shot

STRATA = [("Ip<0.38", -np.inf, 0.38), ("Ip 0.38-0.42", 0.38, 0.42), ("Ip>=0.42", 0.42, np.inf)]
LOW = 0.38  # MA
P_ON = 0.3  # MW rise of injected ECRH that marks a power step-up


def stratum_of(ip):
    for name, lo, hi in STRATA:
        if lo <= ip < hi:
            return name
    return None


def run_all_constants():
    """Switches of every detector in every discharge, for the full-data constants and each CV repeat."""
    cp = json.loads((DET_DIR / "cv_picks.json").read_text())
    sidx = {s: i for i, s in enumerate(cp["shots"])}
    n_rep = len(next(iter(cp["picks"].values())))
    final = json.loads((DET_DIR / "constants.json").read_text())["final"]
    data = load_all()
    ref = load_reference()
    ev_rows, sw_rows, st_at = [], [], {}
    df, _ = slice_table()
    sets = [("full", -1, lambda name, shot: strip(final[name]))]
    sets += [("heldout", r, lambda name, shot, r=r: strip(cp["picks"][name][r][sidx[shot]])) for r in range(n_rep)]
    for tag, rep, cfn in sets:
        for shot, d in data.items():
            ev = ref[ref["shot"] == shot]
            g = df[df["shot"] == shot]
            for det, name in DETS.items():
                inp, kind = name.split("-")
                _, st = detect(d, inp, kind, cfn(name, shot))
                sw = switches(d["t"], st, d["i0"])
                r, x = time_shot(shot, ev, sw, det)
                unm = {round(z["t_det"], 6) for z in x}
                for z in r:
                    ev_rows.append(dict(z, constants=tag, rep=rep))
                for ts, k in sw:
                    sw_rows.append(dict(shot=shot, det=det, constants=tag, rep=rep, t_switch=ts, kind=k,
                                        unmatched=round(ts, 6) in unm))
                st_at[(tag, rep, det, shot)] = st[slice_index(d["t"], g["time"])]
    ev = pd.DataFrame(ev_rows)
    ev["delay"] = ev["t_det"] - ev["t_onset"]
    return ev, pd.DataFrame(sw_rows), st_at, n_rep


def shot_strata(df):
    med = df.groupby("shot")["Ip"].median()
    span = df.groupby("shot")["Ip"].agg(lambda v: len({stratum_of(x) for x in v}))
    return med.map(stratum_of), int((span > 1).sum())


def strata_table(ev, sw, n_rep):
    with open(DET_DIR / "oof.pkl", "rb") as f:  # written by detector_eval.run_cv (trusted, local)
        oofd = pickle.load(f)
    odf, oof = oofd["df"], oofd["oof"]
    y = odf["y"].to_numpy()
    sstr, n_straddle = shot_strata(odf)
    rows = []
    for sname, lo, hi in STRATA:
        m = ((odf["Ip"] >= lo) & (odf["Ip"] < hi)).to_numpy()
        shots = sstr.index[sstr == sname]
        for det, name in DETS.items():
            o = oof[name][:, m]
            yh, yl = y[m], ~y[m]
            hrec = (o[:, yh]).mean(1) if yh.any() else np.full(len(o), np.nan)
            lrec = (~o[:, yl]).mean(1) if yl.any() else np.full(len(o), np.nan)
            e = ev[(ev["det"] == det) & (ev["kind"] == "LH") & ev["quality"].isin(["A", "B"]) & ev["shot"].isin(shots)]
            eh, ef = e[e["constants"] == "heldout"], e[e["constants"] == "full"]
            u = sw[(sw["det"] == det) & (sw["kind"] == "LH") & sw["unmatched"] & sw["shot"].isin(shots)]
            uh = u[u["constants"] == "heldout"].groupby("rep").size().reindex(range(n_rep), fill_value=0)
            rows.append(dict(
                stratum=sname, detector=name, n_shots=len(shots), n_slices=int(m.sum()), n_H=int(yh.sum()),
                n_L=int(yl.sum()), shots_list=" ".join(str(s) for s in shots) if len(shots) <= 5 else "",
                ip_slice_min=float(odf.loc[m, "Ip"].min()), ip_slice_max=float(odf.loc[m, "Ip"].max()),
                heldout_H_recall=float(np.mean(hrec)), heldout_L_recall=float(np.mean(lrec)),
                heldout_ba=float(np.mean(0.5 * (hrec + lrec))) if yh.any() and yl.any() else np.nan,
                heldout_slices_wrong=float((o != y[m]).sum(1).mean()),
                n_LH_ref_AB=int(len(ef)), heldout_LH_detected=float(eh["t_det"].notna().sum() / n_rep),
                full_LH_detected=int(ef["t_det"].notna().sum()),
                heldout_unmatched_LH=float(uh.mean()), heldout_unmatched_LH_min=int(uh.min()),
                heldout_unmatched_LH_max=int(uh.max()),
                full_unmatched_LH=int((u["constants"] == "full").sum())))
    out = pd.DataFrame(rows)
    out.attrs["n_shots_straddling_strata"] = n_straddle
    return out


def ip_window(d, a=None, b=None):
    t = d["t"]
    a = t[d["i0"]] if a is None else a
    b = t[-1] if b is None else b
    m = (t >= a) & (t <= b)
    return float(np.nanmin(d["ip"][m])), float(np.nanmax(d["ip"][m])), float(np.nanmean(d["ip"][m]))


def stored_energy_step(shot, t_lh):
    """rt-W_MHD and offline EFIT W before / after the first ECRH step-up (> P_ON MW) in the flat-top.

    Before: 0.3-0.02 s before the step; after: from 0.15 s after it to 0.05 s before the first catalogue L-H
    event (or 1 s after the step if there is none), i.e. the L-mode plateau at the new power.
    """
    raw = load(shot)
    t = raw["t"].astype(np.float64)
    pec = np.nan_to_num(raw["sum_inject_PECRH"].astype(np.float64)) * 1e-6
    t0 = raw["meta"]["flat_top_start"]
    prev = pd.Series(pec).rolling(250, min_periods=50).mean().shift(50).to_numpy()  # mean over t-0.3..t-0.05 s
    on = np.flatnonzero((t >= t0) & (pec - prev > P_ON))
    if not len(on):
        return {}
    t_on = float(t[on[0]])
    pre = (t >= t_on - 0.3) & (t < t_on - 0.02)
    post_end = t_lh - 0.05 if np.isfinite(t_lh) else t_on + 1.0
    post = (t >= t_on + 0.15) & (t < post_end)
    w = raw["PFSWMHD"].astype(np.float64) * 1e-3
    te = raw["efit_t"].astype(np.float64)
    we = raw["efit_WMHD"].astype(np.float64) * 1e-3
    pe = (te >= t_on - 0.3) & (te < t_on - 0.02)
    po = (te >= t_on + 0.15) & (te < post_end)
    r = dict(t_ecrh_on=t_on, pec_pre_MW=float(np.nanmean(pec[pre])), pec_post_MW=float(np.nanmean(pec[post])),
             pre_window=f"{t_on - 0.3:.3f}-{t_on - 0.02:.3f}", post_window=f"{t_on + 0.15:.3f}-{post_end:.3f}",
             wrt_pre_kJ=float(np.nanmean(w[pre])), wrt_post_kJ=float(np.nanmean(w[post])),
             wefit_pre_kJ=float(np.nanmean(we[pe])) if pe.any() else np.nan,
             wefit_post_kJ=float(np.nanmean(we[po])) if po.any() else np.nan,
             n_efit_pre=int(pe.sum()), n_efit_post=int(po.sum()))
    r["wrt_ratio"] = r["wrt_post_kJ"] / r["wrt_pre_kJ"] if r["wrt_pre_kJ"] > 1 else np.nan
    r["wefit_ratio"] = r["wefit_post_kJ"] / r["wefit_pre_kJ"] if r["wefit_pre_kJ"] > 1 else np.nan
    return r


def low_current(ev, sw, st_at, n_rep):
    """One row per (low-current discharge, detector, constants)."""
    df, _ = slice_table()
    data = load_all()
    ref = load_reference()
    low = sorted(df.loc[df["Ip"] < LOW, "shot"].unique())
    shot_rows, det_rows = [], []
    for shot in low:
        d = data[shot]
        g = df[df["shot"] == shot]
        meta = load(shot)["meta"]
        lh = ref[(ref["shot"] == shot) & (ref["kind"] == "LH")]
        t_lh = float(lh["t_onset"].min()) if len(lh) else np.nan
        a, b, mu = ip_window(d)
        sr = dict(shot=shot, n_slices=len(g), labels="".join(g["rightmode"]),
                  slice_times=" ".join(f"{x:.1f}" for x in g["time"]),
                  ip_slices=" ".join(f"{x:.3f}" for x in g["Ip"]),
                  meta_flat_top=f"{meta['flat_top_start']:.3f}-{meta['flat_top_end']:.3f}",
                  analysed_window=f"{d['t'][d['i0']]:.3f}-{d['t'][-1]:.3f}",
                  ip_window_min=a, ip_window_max=b, ip_window_mean=mu,
                  catalogue_LH=" ".join(f"{x:.3f}({q})" for x, q in zip(lh["t_onset"], lh["quality"])) or "none")
        sr.update(stored_energy_step(shot, t_lh))
        shot_rows.append(sr)
        y = (g["rightmode"] == "H").to_numpy()
        for det, name in DETS.items():
            for tag in ("full", "heldout"):
                reps = [-1] if tag == "full" else list(range(n_rep))
                corr = np.mean([st_at[(tag, r, det, shot)] == y for r in reps], axis=0)
                s = sw[(sw["shot"] == shot) & (sw["det"] == det) & (sw["constants"] == tag)]
                slh = s[s["kind"] == "LH"]
                first = slh.groupby("rep")["t_switch"].min().reindex(reps)
                e = ev[(ev["shot"] == shot) & (ev["det"] == det) & (ev["constants"] == tag) & (ev["kind"] == "LH")]
                unm = slh[slh["unmatched"]].groupby("rep").size().reindex(reps, fill_value=0)
                ip_first = [float(np.interp(x, d["t"], d["ip"])) for x in first.dropna()]
                r = dict(shot=shot, detector=name, constants=tag, n_runs=len(reps),
                         slice_correct_frac=" ".join(f"{c:.1f}" for c in corr),
                         slices_wrong_mean=float((1 - corr).sum()),
                         first_LH_switch_min=float(first.min()), first_LH_switch_max=float(first.max()),
                         runs_with_LH_switch=int(first.notna().sum()),
                         ip_at_first_LH_switch=float(np.mean(ip_first)) if ip_first else np.nan,
                         unmatched_LH_mean=float(unm.mean()),
                         catalogue_LH_detected_frac=float(e["t_det"].notna().mean()) if len(e) else np.nan,
                         catalogue_LH_delay_ms_mean=float(e["delay"].mean() * 1e3) if e["delay"].notna().any() else np.nan,
                         catalogue_LH_delay_ms_min=float(e["delay"].min() * 1e3) if e["delay"].notna().any() else np.nan,
                         catalogue_LH_delay_ms_max=float(e["delay"].max() * 1e3) if e["delay"].notna().any() else np.nan)
                if np.isfinite(t_lh):
                    r["first_LH_switch_minus_ref_s"] = float(first.mean() - t_lh) if first.notna().any() else np.nan
                # verdict: a labelled slice wrong in most runs, a missed catalogue L-H, or an unmatched L->H switch
                bad_slice = bool(((1 - corr) >= 0.5).any())
                missed = bool(len(e) and e["t_det"].notna().mean() < 0.5)
                extra = bool(unm.mean() >= 0.5)
                r.update(fail_slices=bad_slice, fail_missed_LH=missed, fail_unmatched_LH=extra,
                         verdict="fails" if (bad_slice or missed or extra) else "succeeds")
                det_rows.append(r)
    return pd.DataFrame(shot_rows), pd.DataFrame(det_rows)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 40)
    TIMING_DIR.mkdir(parents=True, exist_ok=True)
    ev, sw, st_at, n_rep = run_all_constants()
    strata = strata_table(ev, sw, n_rep)
    strata.to_csv(TIMING_DIR / "current_strata.csv", index=False, float_format="%.4f")
    print("discharges whose slices straddle two strata:", strata.attrs["n_shots_straddling_strata"])
    print(strata.round(3).to_string())
    shots, dets = low_current(ev, sw, st_at, n_rep)
    shots.to_csv(TIMING_DIR / "current_low_shots.csv", index=False, float_format="%.4f")
    dets.to_csv(TIMING_DIR / "current_low_detectors.csv", index=False, float_format="%.4f")
    print(shots.T.to_string())
    print(dets.round(3).to_string())


if __name__ == "__main__":
    main()
