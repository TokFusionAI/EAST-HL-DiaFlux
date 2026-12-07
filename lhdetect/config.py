"""Paths and constants."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _env_path(name, default):
    """Path from environment variable `name`, else `default`."""
    return Path(os.environ[name]).expanduser().resolve() if os.environ.get(name) else default


# Locations are overridable; see README.md ("Data and output locations").
DATA_DIR = _env_path("HLDIA_DATA_DIR", ROOT_DIR / "data")
OUTPUT_DIR = _env_path("HLDIA_OUTPUT_DIR", ROOT_DIR / "outputs")
RAW_DB = _env_path("HLDIA_RAW_DB", DATA_DIR / "raw")  # per-shot HDF5 files
XLSX_PATH = DATA_DIR / "datasets" / "A_Final_DataSet_diaop1a_HL_Picec.xlsx"
SHEET_NAME = "Fianl_dataset"

WORK_DIR = _env_path("HLDIA_WORK_DIR", OUTPUT_DIR / "transition_study")  # cache and intermediates
CACHE_DIR = WORK_DIR / "cache"  # per-shot 1 kHz waveforms
REF_DIR = WORK_DIR / "reference"  # reference transition catalogue
LOOP_DIR = WORK_DIR / "loop_physics"  # loop calibration
DET_DIR = WORK_DIR / "detector"  # detector tuning and slice accuracy
TIMING_DIR = WORK_DIR / "synthesis"  # transition timing and current dependence
FIG_DIR = OUTPUT_DIR / "figures"  # manuscript figures
TAB_DIR = OUTPUT_DIR / "tables"  # manuscript tables and quoted numbers

FS = 1000.0  # common analysis grid (Hz)
T0, T1 = -1.0, 11.5  # analysis window (s)
PRE_WINDOW = (-0.5, -0.1)  # pre-breakdown baseline window (s)
ECRH_ABS = 0.9  # absorbed ECRH fraction used by the curated data set

LOOP = "Diaop1a"  # the raw diamagnetic-loop channel
NE_KEY = "DFSDEV2"  # line-averaged density
CS = [f"PCPF{i}" for i in range(1, 7)]  # central-solenoid coil currents PF1-6

# Discharges not used in the analysis.  Applied in cache.dataset_shots() and cache.reference_table(),
# so every stage sees the same discharges, slices and events.
EXCLUDED_SHOTS = (151248, 151266, 151270, 151431, 151581, 152244, 152514, 156149)
