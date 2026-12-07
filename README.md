# Raw diamagnetic-loop flux for L/H state monitoring on EAST

Code that reproduces the figures, tables and quoted numbers of the manuscript "Reconstruction-free confinement-state monitoring with a raw diamagnetic loop in ECRH-heated EAST plasmas".

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## Data

No data are distributed with this repository. They belong to the EAST team and are available from them on reasonable request.

Locations are set by environment variables. Unset variables fall back to folders inside this repository, which git ignores.

| Variable | Default | Content |
|---|---|---|
| `HLDIA_DATA_DIR` | `data/` | `datasets/A_Final_DataSet_diaop1a_HL_Picec.xlsx`, the curated slice table |
| `HLDIA_RAW_DB` | `<data dir>/raw/` | per-shot HDF5 files `<group>/<shot>.h5` for the groups `DiaLoopsDiag`, `Da`, `PCSEASTRaw`, `SubPCSEAST`, `EAST2nd`, `EFIT` |
| `HLDIA_OUTPUT_DIR` | `outputs/` | `figures/` and `tables/` of the manuscript |
| `HLDIA_WORK_DIR` | `<output dir>/transition_study/` | waveform cache, reference catalogue, intermediate tables |

## Usage

```bash
bash run_all.sh all       # full chain from the raw shot files
bash run_all.sh detect    # everything downstream of the reference catalogue (about ten minutes on 16 CPUs)
bash run_all.sh figures   # figures and tables from existing intermediates (default)
```

`run_all.sh` lists the stages in order with a one-line description of each. Every stage is a module of `lhdetect/` that can also be run alone with `python -m lhdetect.<name>`.

## Outputs

| Output | Location |
|---|---|
| Figures 1 to 4 | `<output dir>/figures/fig1_traces`, `fig2_calibration`, `fig3_detection`, `fig4_lowcurrent` (PDF and PNG) |
| Table 1 | `<output dir>/tables/table1_wloop.csv` |
| Table 2 | `<output dir>/tables/table2_detection.tex`, read by the manuscript |
| Numbers quoted in the text | `<output dir>/tables/quoted_numbers.csv`, one row per number with its section and source |

The other files in `tables/` are the supporting tables those numbers are taken from.
