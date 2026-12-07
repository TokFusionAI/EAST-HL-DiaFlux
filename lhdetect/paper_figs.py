"""Figures of the manuscript (written to <output dir>/figures as PDF and PNG).

    python -m lhdetect.paper_figs     # needs the intermediates of the whole chain (see run_all.sh)
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cache import dataset_shots, load, reference_table
from .config import DET_DIR, FIG_DIR, NE_KEY, TIMING_DIR
from .detector import detect, prep_shot
from .loop_physics import MODELS, RECOMMENDED, cv_predict, metrics, oof_constants, phi_sub, prepare, w_loop
from .power import causal_mean, centred_mean, heating_power
from .style import INK, MODE_STYLE, MUTED, annotation_box, article_width, grid, panel_label_paper, use_paper

C_LOOP, C_W, C_NE, C_DA = "seagreen", "rebeccapurple", "peru", "gray"


def _save(fig, name, pdf_dpi=600, png_dpi=160):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", dpi=pdf_dpi)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=png_dpi)
    plt.close(fig)


def _final_constants():
    return json.loads((DET_DIR / "constants.json").read_text())["final"]


def fig1_traces(shots=(151216, 153682), tlim=(2.5, 8.5)):
    use_paper()
    df, _ = dataset_shots()
    ref = reference_table()
    const = _final_constants()["loop-A"]
    fig, axes = plt.subplots(4, len(shots), figsize=(article_width(1.0), 5.6), sharex="col")
    for j, shot in enumerate(shots):
        d = load(shot)
        t = d["t"].astype(float)
        m = (t >= tlim[0]) & (t <= tlim[1])
        bt = float(np.abs(df[df["shot"] == shot]["Bt"]).mean())
        # held-out constants (fitted without this discharge), causal 20 ms trailing mean
        wl = causal_mean(w_loop(d, bt, coef=oof_constants(shot)), 20)
        phi = phi_sub(d)
        ps = prep_shot(shot)
        y, st = detect(ps, "loop", "A", const)
        ev = ref[ref["shot"] == shot]
        da_key = ev["da_channel"].iloc[0] if len(ev) else "DAL3"
        da_key = da_key if da_key.startswith("DA") else "DAL3"  # density-timed ("NE") or by-eye events
        ax = axes[0, j]
        ax.plot(t[m], centred_mean(heating_power(d), 50)[m], color=INK, lw=0.9)
        ax.set_ylim(0, 2.2)
        ax2 = ax.twinx()
        ax2.plot(t[m], centred_mean(d[NE_KEY].astype(float), 21)[m], color=C_NE, lw=0.9)
        ax2.set_ylim(0, 5)
        ax2.tick_params(axis="y", colors=C_NE, labelsize=8)
        if j == 0:
            ax.set_ylabel(r"$P_{heat}$ (MW)")
        if j == len(shots) - 1:
            ax2.set_ylabel(r"$\bar n_e$ ($10^{19}$ m$^{-3}$)", color=C_NE)
        ax.set_title(f"#{shot}", fontsize=10)
        ax = axes[1, j]
        ax.plot(t[m], centred_mean(d[da_key].astype(float), 5)[m], color=C_DA, lw=0.5)
        if j == 0:
            ax.set_ylabel(r"$D_\alpha$ (a.u.)")
        ax = axes[2, j]
        ax.plot(t[m], d["PFSWMHD"][m] * 1e-3, color=C_W, lw=0.9, label="real-time EFIT")
        ax.plot(t[m], wl[m], color=C_LOOP, lw=0.9, label=r"$\hat W_{loop}$")
        te = d["efit_t"]
        me = (te >= tlim[0]) & (te <= tlim[1])
        ax.plot(te[me], d["efit_WMHD"][me] * 1e-3, ".", color=INK, ms=2.5, label="EFIT")
        if j == 0:
            ax.set_ylabel(r"$W$ (kJ)")
            ax.legend(fontsize=7, loc="upper left", frameon=False, ncol=1, handlelength=1.2)
        ax = axes[3, j]
        ax.plot(t[m], centred_mean(phi, 5)[m], color=C_LOOP, lw=0.9)
        ax.axhline(-(const["c"] + const["h"]), color=INK, ls="--", lw=0.6)
        ax.axhline(-(const["c"] - const["h"]), color=INK, ls=":", lw=0.6)
        if j == 0:
            ax.set_ylabel(r"$\Phi_{sub}$ (mWb)")
        ax.set_xlabel("Time (s)")
        ts = ps["t"]
        for ax in axes[:, j]:
            ylo, yhi = ax.get_ylim()
            ax.fill_between(ts, ylo, yhi, where=st & (ts >= ps["t"][ps["i0"]]), color=MODE_STYLE["H"]["color"],
                            alpha=0.10, lw=0, zorder=0)
            ax.set_ylim(ylo, yhi)
            for _, e in ev.iterrows():
                ax.axvline(e["t_ref"], color=INK, lw=0.7, ls="-" if e["kind"] == "LH" else "-.")
            ax.set_xlim(*tlim)
            ax.tick_params(labelsize=8)
    for i, letter in enumerate("abcd"):
        panel_label_paper(axes[i, 0], letter, dx=-0.17, dy=0.86)
    fig.subplots_adjust(left=0.105, right=0.915, top=0.95, bottom=0.085, hspace=0.12, wspace=0.22)
    _save(fig, "fig1_traces")


def fig4_lowcurrent(shots=(152303, 153336), tlim=((2.0, 6.0), (1.5, 5.0))):
    """Low-current failures of the loop detector: fixed thresholds from 0.4 MA applied at 0.25-0.35 MA."""
    use_paper()
    ref = reference_table()
    consts = _final_constants()
    cl, cw = consts["loop-A"], consts["wmhd-A"]
    fig, axes = plt.subplots(3, len(shots), figsize=(article_width(1.0), 4.3), sharex="col")
    for j, (shot, lim) in enumerate(zip(shots, tlim)):
        d = load(shot)
        t = d["t"].astype(float)
        m = (t >= lim[0]) & (t <= lim[1])
        phi = phi_sub(d)
        ps = prep_shot(shot)
        ts = ps["t"]
        ms = (ts >= lim[0]) & (ts <= lim[1])
        _, st = detect(ps, "loop", "A", cl)
        ev = ref[ref["shot"] == shot]
        ax = axes[0, j]
        ax.plot(t[m], centred_mean(heating_power(d), 50)[m], color=INK, lw=0.9)
        ax.set_ylim(0, 2.2)
        ax2 = ax.twinx()
        ax2.plot(ts[ms], np.abs(ps["ip"][ms]), color=C_NE, lw=0.9)
        ax2.set_ylim(0, 0.5)
        ax2.tick_params(axis="y", colors=C_NE, labelsize=8)
        if j == 0:
            ax.set_ylabel(r"$P_{heat}$ (MW)")
        if j == len(shots) - 1:
            ax2.set_ylabel(r"$I_p$ (MA)", color=C_NE)
        ax.set_title(f"#{shot}", fontsize=10)
        ax = axes[1, j]
        ax.plot(t[m], d["PFSWMHD"][m] * 1e-3, color=C_W, lw=0.9)
        ax.axhline(cw["c"] + cw["h"], color=INK, ls="--", lw=0.6)
        ax.set_ylim(0, 125)
        if j == 0:
            ax.set_ylabel(r"$W$ (kJ)")
        ax = axes[2, j]
        ax.plot(t[m], centred_mean(phi, 5)[m], color=C_LOOP, lw=0.9)
        ax.axhline(-(cl["c"] + cl["h"]), color=INK, ls="--", lw=0.6)
        ax.axhline(-(cl["c"] - cl["h"]), color=INK, ls=":", lw=0.6)
        if j == 0:
            ax.set_ylabel(r"$\Phi_{sub}$ (mWb)")
        ax.set_xlabel("Time (s)")
        for ax in axes[:, j]:
            ylo, yhi = ax.get_ylim()
            ax.fill_between(ts, ylo, yhi, where=st & (ts >= ts[ps["i0"]]), color=MODE_STYLE["H"]["color"],
                            alpha=0.10, lw=0, zorder=0)
            ax.set_ylim(ylo, yhi)
            for _, e in ev.iterrows():
                ax.axvline(e["t_ref"], color=INK, lw=0.7, ls="-" if e["kind"] == "LH" else "-.")
            ax.set_xlim(*lim)
            ax.tick_params(labelsize=8)
    for i, letter in enumerate("abc"):
        panel_label_paper(axes[i, 0], letter, dx=-0.17, dy=0.86)
    fig.subplots_adjust(left=0.105, right=0.915, top=0.94, bottom=0.105, hspace=0.12, wspace=0.22)
    _save(fig, "fig4_lowcurrent")


def curated_labels(t, df):
    """Attach the expert H/L label to the nearest EFIT point (<= 60 ms) of each labelled slice."""
    lab = np.full(len(t), "", dtype=object)
    pos = {s: (g["time"].to_numpy(), np.flatnonzero(t["shot"].to_numpy() == s)) for s, g in t.groupby("shot")}
    for _, r in df.iterrows():
        if r["shot"] not in pos:
            continue
        tt, idx = pos[r["shot"]]
        j = int(np.argmin(np.abs(tt - r["time"])))
        if abs(tt[j] - r["time"]) <= 0.06:
            lab[idx[j]] = r["rightmode"]
    return lab


def fig2_calibration():
    use_paper()
    t, _ = prepare()
    df, _ = dataset_shots()
    pred, _ = cv_predict(t, MODELS[RECOMMENDED], "W")
    lab = curated_labels(t, df)
    ip = t.groupby("shot")["LMSIP"].transform("mean").to_numpy() * 1e-3
    near = np.abs(ip - 400) < 15
    W = t["W"].to_numpy()
    phi = t["phi"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(article_width(1.0), 3.05))
    ax = axes[0]
    ax.scatter(W[near], phi[near], s=1.5, color="silver", lw=0, rasterized=True, label="all flat-top points")
    for m in ("L", "H"):
        k = near & (lab == m)
        st = MODE_STYLE[m]
        ax.scatter(W[k], phi[k], s=9, color=st["color"], marker=st["marker"], lw=0, label=st["label"] + " (labelled)", zorder=3)
    c = np.polyfit(W[near], phi[near], 1)
    xx = np.array([W[near].min(), W[near].max()])
    ax.plot(xx, np.polyval(c, xx), color="k", lw=1.0, label=f"fit: {c[0] * 1e2:.2f} mWb / 100 kJ")
    r = np.corrcoef(W[near], phi[near])[0, 1]
    annotation_box(ax, f"$I_p$ = 0.4 MA, {int(len(np.unique(t['shot'].to_numpy()[near])))} discharges\n$r$ = {r:.3f}", loc="lower left", fontsize=8)
    ax.set_xlabel(r"$W_{MHD}$ (EFIT) (kJ)")
    ax.set_ylabel(r"$\Phi_{sub}$ (mWb)")
    ax.legend(loc="upper right", fontsize=7, handletextpad=0.3)
    grid(ax)
    panel_label_paper(ax, "a", dx=-0.12)
    ax = axes[1]
    ax.scatter(W, pred, s=1.5, color="silver", lw=0, rasterized=True)
    for m in ("L", "H"):
        k = lab == m
        st = MODE_STYLE[m]
        ax.scatter(W[k], pred[k], s=9, color=st["color"], marker=st["marker"], lw=0, zorder=3)
    lim = [0, 250]
    ax.plot(lim, lim, color="k", lw=0.8, ls="--")
    mt = metrics(W, pred, t["shot"])
    annotation_box(ax, f"held-out (5-fold by discharge)\n{t['shot'].nunique()} discharges, {len(t)} points\n$R^2$ = {mt['R2']:.3f}\nRMS error = {mt['RMSE']:.1f} kJ",
                   loc="lower right", fontsize=8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(r"$W_{MHD}$ (EFIT) (kJ)")
    ax.set_ylabel(r"$\hat{W}_{loop}$ (kJ)")
    grid(ax)
    panel_label_paper(ax, "b", dx=-0.17)
    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig2_calibration", pdf_dpi=300, png_dpi=300)


def fig3_detection():
    use_paper()
    bs = pd.read_csv(DET_DIR / "ba_bootstrap.csv").set_index("quantity")
    nt = pd.read_csv(DET_DIR / "label_free.csv")
    nt = nt[nt["rule"] == "midpoint"].set_index("input")
    cur = pd.read_csv(TIMING_DIR / "operating_curve.csv")
    ho = pd.read_csv(TIMING_DIR / "timing_heldout_per_repeat.csv")
    ho = ho[ho["kind"] == "LH"]
    items = [("loop-A", r"$\Phi_{sub}$", C_LOOP), ("loop-B", r"$\Phi_{sub}/I_p^2$", C_LOOP),
             ("wmhd-A", "real-time\nEFIT", C_W), ("ne-A", r"$\bar n_e$", C_NE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(article_width(1.0), 2.75), gridspec_kw={"width_ratios": [1.0, 1.15]})
    for i, (k, lab, c) in enumerate(items):
        est = bs.loc[k, "estimate"]
        yerr = [[est - bs.loc[k, "ci_lo"]], [bs.loc[k, "ci_hi"] - est]]
        a.errorbar(i - 0.12, est, yerr=yerr, fmt="o", color=c, ms=5, capsize=2.5, lw=1,
                   mec=INK, mew=0.5, label="tuned on training discharges" if i == 0 else None)
        if k in nt.index:
            a.errorbar(i + 0.12, nt.loc[k, "ba"], yerr=[[nt.loc[k, "ba"] - nt.loc[k, "ba_ci_lo"]],
                                                        [max(nt.loc[k, "ba_ci_hi"] - nt.loc[k, "ba"], 0.0)]],
                       fmt="D", mfc="white", mec=c, color=c, ms=5, mew=1.1, capsize=2.5, lw=0.8,
                       label="label-free thresholds" if i == 0 else None)
    a.set_xticks(range(len(items)))
    a.set_xticklabels([x[1] for x in items], fontsize=8)
    a.set_ylim(0.8, 1.01)
    a.set_ylabel("Balanced accuracy")
    a.legend(fontsize=7, loc="lower left", frameon=False)
    grid(a, "y")
    det_of = {"loop-A": "loop", "wmhd-A": "wmhd"}
    for name, c, lab in (("loop-A", C_LOOP, r"$\Phi_{sub}$"), ("wmhd-A", C_W, "real-time EFIT")):
        g = cur[cur["detector"] == name].sort_values("offset_frac")
        g = g[g["offset_frac"].between(-0.4, 0.15 + 1e-9)]  # includes the fastest rt-EFIT point with <= 7 unmatched (+0.15)
        b.plot(g["n_unmatched_LH"], g["delay_med_ms"], "-", color=c, lw=0.9, marker=".", ms=3, label=f"{lab}, threshold scan")
        t0 = g[g["tuned"]].iloc[0]
        b.plot(t0["n_unmatched_LH"], t0["delay_med_ms"], "o", color=c, mec=INK, mew=0.5, ms=6)
        h = ho[ho["det"] == det_of[name]]
        b.errorbar(h["n_unmatched"].mean(), h["delay_med_ms"].mean(),
                   xerr=[[h["n_unmatched"].mean() - h["n_unmatched"].min()], [h["n_unmatched"].max() - h["n_unmatched"].mean()]],
                   yerr=[[h["delay_med_ms"].mean() - h["delay_med_ms"].min()], [h["delay_med_ms"].max() - h["delay_med_ms"].mean()]],
                   fmt="s", mfc="white", mec=c, color=c, ms=5, mew=1.1, lw=0.8, capsize=2)
    b.plot([], [], "o", color=MUTED, mec=INK, mew=0.5, ms=5, label="constants tuned on all discharges")
    b.plot([], [], "s", mfc="white", mec=MUTED, ms=5, mew=1.1, label="held-out constants (10 repeats)")
    b.set_xlim(0, 36)
    b.set_ylim(0, 290)
    b.set_xlabel(r"Unmatched L$\to$H switches")
    b.set_ylabel("Median L–H delay (ms)")
    b.legend(fontsize=6.5, loc="upper right", frameon=False)
    grid(b)
    panel_label_paper(a, "a", dx=-0.16, dy=1.0)
    panel_label_paper(b, "b", dx=-0.12, dy=1.0)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.93, bottom=0.165, wspace=0.27)
    _save(fig, "fig3_detection")


if __name__ == "__main__":
    fig1_traces()
    fig2_calibration()
    fig3_detection()
    fig4_lowcurrent()
    print("figures in", FIG_DIR)
