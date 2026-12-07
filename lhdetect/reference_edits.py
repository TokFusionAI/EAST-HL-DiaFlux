"""Recorded manual review of the automatic reference catalogue.

Every deviation of transitions.csv from the output of reference.detect() is
listed here and applied by reference_build.apply_edits().  Operations:

    ("drop", t1, t2, ...)                      remove automatic events (matched within 0.1 s)
    ("grade", t, quality[, note[, t_unc]])     keep the automatic time, set the grade
    ("move", t_auto, t_guess, basis, quality, note)
                                               re-time an automatic event -> source "auto-adjusted"
    ("add", t_guess, kind, basis, quality, note)
                                               hand-seeded event -> source "manual"
    ("first_step", t_event, t_first)           two-step H-L: time of the first step (density collapse)
    ("init", "H"), ("flag", ...), ("note", text)

"move" takes an optional 7th element, the half-width (s) of the search window.

For "move"/"add" the recorded time is not the hand-picked guess but the
signal-defined time nearest to it (reference_build.refine): basis "DALx"/"DAUx"
= mid-level crossing of the D-alpha baseline step, "NE" = slope break
of the line-averaged density, "fixed" = read off by eye (gradual transitions only, grade C).

The review was done on contact sheets that also show W_MHD and the
diamagnetic-loop trace, i.e. it was NOT blind to the quantity the catalogue is
meant to validate.  W_MHD was used as context to decide WHETHER a D-alpha /
density event is a confinement transition; it was never used to set a time.

Conventions adopted during the review
-------------------------------------
* H->L needs D-alpha returning to its L-mode level.  A D-alpha step-up inside
  an H phase with the density staying high (and often W_MHD rising, or
  H-labelled slices afterwards) is a regime change inside H-mode, not a
  back-transition: dropped, shot flagged "Da_stepup_in_H".
* Back-transitions out of the high-density H phase are often two-step: first a
  density collapse with a partial D-alpha rise into a low-density, low-D-alpha
  state that experts label H where it persists (153951, 153965), then the full
  D-alpha return.  The H->L time t_ref is the second step (entry into L-mode);
  the first step is kept in the column t_first_step; shot flagged "two_step_HL".
* W/density overshoot relaxing ~0.3 s after an L->H at a power step is not a
  back-transition: dropped ("post_LH_relaxation").
* Density blips from pellets / SMBI and events inside the termination phase
  are dropped.
"""

DA_ONLY = "D-alpha step only, no density signature"
REGIME = "D-alpha step-up inside H phase (density stays high): regime change, not H-L"
RELAX = "W/density overshoot relaxing after L-H, not a back-transition"
PUFF = "transient density/D-alpha blip (puff/pellet-like), not a transition"
TERM = "termination phase, not catalogued"
MODUL = "modulated ECRH; oscillating phase before, time uncertain"
TWO = "two-step: density collapse and partial D-alpha rise at t_first_step, full D-alpha return here"
TAKEOFF = "density take-off, no D-alpha drop; automatic time was early"

EDITS = {
    151219: [("grade", 8.838, "B"), ("grade", 9.535, "C", "0.4 s before end of flattop, weak D-alpha change")],
    151221: [("drop", 9.390), ("note", "9.4-9.6 s: D-alpha burst at the end of the flattop, not catalogued")],
    151223: [("grade", 6.175, "B", "D-alpha strongly rising before; disruption at 7.1 s")],
    151270: [("grade", 3.454, "C", "brief weak H phase (0.2 s)"), ("grade", 3.643, "C", "brief weak H phase (0.2 s)"),
             ("grade", 6.469, "C", "brief back-transition (0.3 s)"), ("grade", 6.776, "C", "brief back-transition (0.3 s)")],
    151581: [("drop", 3.074, 3.256, 4.063, 4.264, 5.064, 6.275), ("flag", "periodic_perturbation"),
             ("note", "3.07 s: " + RELAX + "; 1 Hz periodic W/D-alpha blips (4.1, 5.1, 6.2 ... s) with W rising are not transitions")],
    151941: [("grade", 5.765, "C", "DAL3 saturating before"), ("drop", 8.408),
             ("note", "8.4 s: brief W/density dip with D-alpha burst, recovers within 0.3 s; not catalogued")],
    152055: [("drop", 9.553), ("note", "9.55 s: large ELM-like event, W dip 10 % and recovery")],
    152303: [("drop", 2.009, 3.430, 3.535, 3.693, 4.454, 4.575), ("flag", "dithering"),
             ("note", "2.0 s density jump is ohmic (no ECRH); 3.4-3.7 s dithering at 0.75 MW not catalogued; D-alpha bursts 4.2-4.6 s after the L-H")],
    152304: [("drop", 2.036, 3.428, 3.537, 3.685, 4.451, 4.554), ("flag", "dithering"),
             ("note", "2.0 s density jump is ohmic (no ECRH); 3.3-3.9 s dithering at 0.75 MW not catalogued")],
    152498: [("grade", 7.454, "C", "density -16 % and W drop 0.17 s after a power step-down, D-alpha barely changes; H-L or degraded H unclear")],
    152500: [("move", 8.026, 7.50, "NE", "C", "abrupt density drop -14 % with D-alpha spike, W falling; H-L or degraded H unclear")],
    152505: [("drop", 4.595, 4.700), ("note", PUFF)],
    152514: [("drop", 3.740), ("note", "3.74 s: end of density ramp (gas), W unchanged")],
    152552: [("drop", 4.479, 4.664), ("flag", "dithering"), ("note", "density dip at 4.5-4.7 s with D-alpha staying low: not catalogued")],
    152573: [("grade", 3.223, "B"), ("grade", 3.701, "B", DA_ONLY)],
    152578: [("drop", 6.069, 9.054), ("flag", "Da_stepup_in_H"), ("note", "6.07 s: " + REGIME + " (W rises)")],
    152997: [("grade", 7.629, "C", "at power step-down; D-alpha saturates, density does not drop")],
    152998: [("grade", 7.571, "B", "D-alpha x3, density -30 %"),
             ("move", 7.722, 7.93, "DAU4", "C", "recovery before termination"),
             ("grade", 8.088, "C", "second collapse shortly before termination")],
    152999: [("drop", 4.527), ("flag", "Da_stepup_in_H"), ("note", "4.53 s: " + REGIME + "; slices after it are labelled H")],
    153013: [("move", 4.421, 3.58, "DAL3", "B", DA_ONLY)],
    153197: [("drop", 9.081), ("move", 6.670, 7.00, "DAL3", "B", TWO), ("first_step", 7.00, 6.67), ("flag", "two_step_HL"),
             ("note", "9.08 s: D-alpha drop at power step-down, W falls")],
    153244: [("grade", 4.245, "C", "brief back-transition (0.12 s)"), ("grade", 4.367, "C", "brief back-transition (0.12 s)")],
    153261: [("drop", 6.342), ("flag", "Da_stepup_in_H"),
             ("note", "6.34 s: D-alpha x5, W -18 %, density -4 %: same event type as 152999 (labelled H afterwards); no label after it here, state after 6.3 s uncertain")],
    153264: [("note", "6.3 s: density rise into the disruption")],
    153422: [("note", PUFF)],
    153669: [("drop", 2.970, 3.072), ("note", PUFF)],
    153833: [("drop", 7.735, 8.121, 8.283), ("flag", "no_clear_signature"),
             ("note", "from 7.7 s: D-alpha saturated, density rising to 8e19, W decaying into the disruption; H-L time not identifiable")],
    153884: [("drop", 3.993, 4.152), ("add", 3.21, "LH", "DAL3", "B"),
             ("add", 5.38, "HL", "DAL3", "B", "from low-density H phase; density drop precedes by 0.1 s"), ("flag", "two_step_HL")],
    153965: [("drop", 4.172), ("flag", "two_step_HL"),
             ("note", "4.17 s: density collapse into low-density, low-D-alpha state that is labelled H; no full D-alpha return, no H-L")],
    153967: [("drop", 4.422, 4.751), ("move", 4.926, 5.09, "DAL3", "B", TWO, 0.06), ("first_step", 5.09, 4.93), ("flag", "two_step_HL"), ("note", "density dip 4.4-4.75 s with D-alpha staying low: not catalogued")],
    153970: [("drop", 3.726), ("note", RELAX)],
    154038: [("drop", 3.937, 4.087), ("move", 4.290, 4.57, "DAL3", "B", TWO), ("first_step", 4.57, 4.29), ("flag", "two_step_HL"),
             ("note", "expert label L at 4.5 s falls inside the intermediate state between the two steps (4.29-4.57 s)")],
    154206: [("grade", 9.230, "B")],
    154211: [("grade", 7.525, "B", "density decays gradually from 6.9 s; time is the D-alpha step"), ("drop", 6.688), ("add", 3.50, "LH", "fixed", "C", "gradual transition with dithering, D-alpha declining over 3.45-3.8 s"),
             ("flag", "dithering"), ("note", "periodic density/W dips at 4.9, 5.7, 6.5 s with D-alpha bursts not catalogued")],
    154497: [("note", "expert label H at 5.5 s lies 0.16 s after a clear H-L (density -35 %, W -27 %, D-alpha up)")],
    154537: [("drop", 7.918), ("note", PUFF)],
    154550: [("drop", 8.119), ("note", PUFF)],
    154551: [("drop", 8.139), ("note", PUFF)],
    154645: [("drop", 4.007), ("add", 7.22, "LH", "DAU4", "B", "DAL3 saturated before; 4.0 s density rise is gas (D-alpha rises, W flat)")],
    154646: [("drop", 4.016, 4.426, 4.567, 4.673, 4.872), ("add", 5.40, "LH", "fixed", "C", "dithering 5.1-5.45 s; DAL3 saturated before"),
             ("flag", "dithering"), ("note", "4.0 s density rise is gas (D-alpha saturates, W flat)")],
    154677: [("move", 6.040, 5.91, "NE", "B", "modulated ECRH; density take-off 0.13 s before the D-alpha drop", 0.06), ("drop", 6.340, 6.470), ("grade", 6.748, "C", "brief back-transition, modulated ECRH"),
             ("move", 7.101, 6.93, "NE", "C", "brief back-transition, modulated ECRH"), ("flag", "modulated_ECRH")],
    154680: [("drop", 5.864, 7.013), ("move", 7.141, 7.76, "DAU4", "C", MODUL + "; D-alpha drop and density jump at 7.76 s"),
             ("flag", "modulated_ECRH", "no_clear_signature")],
    154684: [("drop", 5.906, 6.999), ("grade", 7.596, "C", MODUL), ("grade", 8.711, "B", "0.18 s after ECRH step-down"),
             ("flag", "modulated_ECRH", "no_clear_signature")],
    154686: [("drop", 5.831, 6.375, 6.493, 7.375, 9.118, 9.240), ("note", "D-alpha oscillations 6.3-7.5 s in the modulated phase not catalogued; W decays from 8.3 s; back-transition not identifiable"),
             ("move", 7.488, 7.78, "DAU4", "C", MODUL), ("flag", "modulated_ECRH", "no_clear_signature")],
    154696: [("drop", 5.159, 6.005), ("note", TERM)],
    154697: [("drop", 5.384), ("flag", "modulated_ECRH"), ("note", TERM)],
    154698: [("drop", 6.174), ("flag", "modulated_ECRH"), ("note", TERM)],
    154699: [("grade", 5.159, "C", "D-alpha rising to saturation, W decaying since 3.5 s; termination")],
    154742: [("grade", 2.204, "C", "brief weak H phase (0.3 s, W +10 %)"), ("grade", 2.519, "C", "brief weak H phase (0.3 s, W +10 %)"),
             ("grade", 4.134, "B"), ("drop", 8.077, 8.266, 8.424), ("grade", 7.855, "B")],
    154890: [("note", "3.06 s: density rise 2.5 -> 4 inside H phase (D-alpha rises, W flat)")],
    154912: [("drop", 3.224, 5.220, 5.435, 5.555), ("flag", "Da_stepup_in_H")],
    154913: [("drop", 5.404, 5.544), ("flag", "Da_stepup_in_H")],
    154914: [("drop", 5.066, 5.449), ("flag", "Da_stepup_in_H")],
    154915: [("drop", 5.419, 5.579), ("flag", "Da_stepup_in_H")],
    154916: [("drop", 5.080, 5.526), ("flag", "Da_stepup_in_H")],
    154918: [("drop", 5.098), ("flag", "Da_stepup_in_H")],
    154920: [("drop", 3.223, 5.171, 5.384, 5.522), ("flag", "Da_stepup_in_H")],
    155050: [("drop", 3.104),
             ("note", "3.10 s: D-alpha -30 % and W +30 % at the power step but no density response and all slices labelled L; rejected on the strength of the labels")],
    155712: [("drop", 2.517, 2.848), ("flag", "post_LH_dip"),
             ("note", "W -25 % / density -20 % dip 2.5-2.9 s after the L-H (possible brief back-transition) not catalogued")],
    155787: [("drop", 2.450, 8.475), ("move", 2.124, 2.10, "NE", "B", "density take-off at the power step, D-alpha dip small", 0.06),
             ("note", "2.45 s: " + RELAX)],
    155788: [("drop", 2.220, 8.167), ("move", 2.032, 2.12, "NE", "B", TAKEOFF, 0.06), ("note", RELAX)],
    155794: [("move", 1.913, 2.10, "NE", "B", TAKEOFF, 0.06),
             ("grade", 2.219, "C", "gradual W decay 2.3-2.8 s, time ill-defined; small D-alpha step", 0.2), ("grade", 2.909, "B")],
    155795: [("drop", 2.551), ("flag", "post_LH_dip"),
             ("note", "W -25 % / density -12 % dip at 2.6-3.0 s after the L-H (possible brief back-transition) not catalogued")],
    155798: [("add", 2.11, "LH", "DAU4", "B", "D-alpha drop at the power step with density take-off; automatic candidate lost (density break test)"),
             ("drop", 2.510), ("note", "2.5 s density rise inside H; " + RELAX)],
    155808: [("grade", 2.220, "C", "steady density ramp, no clear break", 0.15), ("drop", 8.693, 8.801, 9.251), ("flag", "dithering", "no_ECRH_data"), ("note", "oscillating phase after 8.5 s not catalogued; ECRH power trace empty")],
    153336: [("drop", 2.006), ("note", "2.0 s density rise at flattop start with D-alpha rising: fuelling, not a transition")],
    155809: [("move", 1.914, 2.08, "NE", "C", "density take-off right at flattop start, no D-alpha signature")],
    155835: [("drop", 2.350, 2.494), ("note", RELAX)],
    155889: [("add", 2.57, "HL", "NE", "C", "dithering, density/W collapse"), ("add", 2.67, "LH", "NE", "C", "dithering"),
             ("add", 3.00, "HL", "NE", "C", "dithering, density/W collapse"), ("add", 3.15, "LH", "NE", "C", "dithering"),
             ("flag", "dithering")],
    156041: [("drop", 5.181, 9.290), ("flag", "Da_stepup_in_H"), ("note", "5.18 s: " + REGIME + " (W rises)")],
    156088: [("drop", 3.551, 3.730), ("note", PUFF)],
    156139: [("drop", 2.547), ("note", RELAX)],
    152244: [("flag", "no_ECRH_data")],
    152777: [("move", 1.970, 2.10, "NE", "B", TAKEOFF, 0.06), ("drop", 2.231, 2.498), ("note", "2.23 s: " + RELAX + "; 2.5 s density rise inside H")],
    153134: [("grade", 3.485, "B", "D-alpha already declining from 3.2 s, final step here"),
             ("move", 4.084, 4.42, "DAL3", "B", TWO), ("first_step", 4.42, 4.08), ("flag", "two_step_HL")],
    153682: [("move", 5.179, 5.52, "DAL3", "B", TWO), ("first_step", 5.52, 5.18), ("flag", "two_step_HL")],
    153684: [("move", 5.116, 5.42, "DAL3", "B", TWO), ("first_step", 5.42, 5.12), ("flag", "two_step_HL")],
    154313: [("move", 2.301, 2.08, "NE", "B", TAKEOFF, 0.06)],
    154322: [("grade", 2.237, "C", "density and D-alpha rising steadily through the power step, no sharp break", 0.15)],
    154745: [("grade", 2.434, "C", "steady density rise after the power step, no clear break", 0.15)],
    155944: [("move", 2.633, 2.50, "NE", "B", "density take-off 0.1 s before the D-alpha drop", 0.08)],
    156123: [("grade", 2.163, "C", "steady density ramp through the power step, no clear break", 0.15)],
    156124: [("grade", 2.180, "C", "steady density ramp through the power step, no clear break", 0.15)],
    156125: [("grade", 2.133, "C", "steady density ramp through the power step, no clear break", 0.15)],
}
