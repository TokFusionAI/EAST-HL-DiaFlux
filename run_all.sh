#!/usr/bin/env bash
# Reproduce the figures, tables and quoted numbers of the manuscript. Usage:
#   bash run_all.sh [all|detect|figures]   (default: figures)
#     all       full chain from the raw shot files: waveform cache, reference catalogue, then `detect`
#     detect    everything downstream of the reference catalogue (loop calibration, detectors, timing,
#               uncertainties), then `figures`; reuses the cache and the reviewed reference/transitions.csv
#     figures   manuscript figures and tables from the existing intermediates
# Locations come from HLDIA_DATA_DIR, HLDIA_RAW_DB, HLDIA_OUTPUT_DIR, HLDIA_WORK_DIR (see README.md).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
what="${1:-figures}"

run_catalogue() {
    python -m lhdetect.cache
    # exit status 3: the recorded review no longer matches the automatic candidates;
    # the reviewed reference/transitions.csv is kept (see lhdetect/reference_build.py)
    python -m lhdetect.reference_build || { rc=$?; [ "$rc" -eq 3 ] || exit "$rc"; }
}

run_detect() {
    python -m lhdetect.loop_table          # EFIT-time point table
    python -m lhdetect.loop_physics        # loop calibration, stored-energy estimate (table 1)
    python -m lhdetect.detector_eval grid  # detector constant grid
    python -m lhdetect.detector_eval cv    # held-out slice accuracy, tuned and held-out constants
    python -m lhdetect.detector_checks     # threshold scan, half-excursion timing, false-alarm audit
    python -m lhdetect.timing_cv           # held-out transition timing, operating curves
    python -m lhdetect.uncertainty         # bootstrap intervals of accuracy and gains
    python -m lhdetect.label_free 200      # label-free thresholds
    python -m lhdetect.lowcurrent          # current strata and low-current discharges
    python -m lhdetect.timing_paired       # paired bootstrap of detection differences
}

run_figures() {
    python -m lhdetect.paper_figs
    python -m lhdetect.paper_tables
}

case "$what" in
    figures) run_figures ;;
    detect)  run_detect; run_figures ;;
    all)     run_catalogue; run_detect; run_figures ;;
    *) echo "unknown target: $what" >&2; exit 2 ;;
esac
