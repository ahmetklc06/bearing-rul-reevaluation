# Does architecture matter for bearing RUL prediction? Code and results

Code, frozen protocol, saved predictions and result files for the manuscript *"Does architecture matter for bearing remaining useful life prediction? A protocol-controlled re-evaluation of deep learning models on FEMTO-ST and XJTU-SY"* (under review). The repository is anonymized for double-anonymous review.

## Contents

| Folder / file | Content |
|---|---|
| `notebooks/` | The ten analysis notebooks (`tur01`–`tur10`), with their outputs as executed |
| `results/` | Files written by the notebooks (`tur1`–`tur10`, one folder per notebook; Tur 8 writes no files) |
| `results/tur4/protocol_final.json` | The protocol frozen before the test evaluation, with its hash (`_sha`) |
| `results/tur4/predictions.zip`, `results/tur10/predictions.zip` | Saved test predictions (one `.npy` file per label, dataset, model, seed and bearing); unzip in place before re-running `tur5`–`tur7` |
| `feature_cache/` | Extracted features (20 time-domain features per snapshot) for all bearings |
| `figures/` | Figures of the manuscript (PNG; PDF where available). Figs. 2, 3, 7, 8 and A2 were re-rendered from the same data with larger fonts and distinct line styles after `tur07` was run |
| `supplementary_analyses.py` | Analyses computed from saved results: Table 8 and Fig. 10 (fixed bearing sets), Table 6 middle block, bearing-balanced constant predictor |
| `make_summary_figures.py` | Figs. 1, 5, 6 and 9 from values in the result files |

Code comments and printed outputs in the notebooks are partly in Turkish. File names in the results use `Sabit tahmin` for the constant predictor.

## Notebooks and manuscript sections

| Notebook | Purpose | Manuscript |
|---|---|---|
| `tur01_verification` | Audit of the preliminary pipeline: label construction, ground truth, earlier FPT rule, MGT parameter count; design of the RMS-based FPT rule | Sections 3.4, 5.7; Figs. A1, 12 |
| `tur02_lobo_validation_condA` | Leave-one-bearing-out (LOBO) validation, within-condition scope, label A | Section 5.1, Table 4 |
| `tur03_labels_and_scope` | LOBO validation for cond-B, pooled-A and pooled-B; FPT rule frozen on training bearings; constant and ridge references | Sections 3.4, 5.1; Table 4 |
| `tur04_final_test` | Re-extraction of FEMTO-ST Bearing1_4 features, remaining validation, protocol freeze, single test evaluation | Sections 3.5, 5.2–5.4; Tables 1, 3, 5–7 |
| `tur05_posthoc_analyses` | Bearing-level bootstrap and sign tests, robust penalty summaries, post-hoc failure analysis | Sections 5.2–5.4, 5.6; Tables A2, A3 |
| `tur06_fpt_sensitivity` | Re-evaluation of saved predictions under 81 FPT-rule settings (raw grid) | Section 5.5 (summarized with `supplementary_analyses.py`) |
| `tur07_figures` | Figures 2–4, 7, 8, 11, 12, A1, A2 | Figures |
| `tur08_lobo_hi_scaling_check` | Effect of fold-wise HI scaling on the FPTs of training bearings | Section 3.5 |
| `tur09_lobo_estar_recheck` | LOBO re-check of the affected folds with fold-wise validation targets | Section 3.5, Table A4 |
| `tur10_estar_test_sensitivity` | Post-hoc test evaluation with the alternative epoch counts | Section 5.5, Table A4 |

## Protocol integrity

All choices for the test evaluation (scenarios, models, epoch counts, metrics, exclusion rules and statistical comparisons) were written to `results/tur4/protocol_final.json` before any test bearing was evaluated; its hash is `7bcd0ffe6e738545`. `results/tur4/test_run_info.json` records the start of the single test run. Analyses in `tur05`–`tur10` and in the two scripts use saved predictions or are explicitly labelled as post-hoc in the manuscript; none of them changed the pre-specified results.

## Data

Raw data are not redistributed.

- FEMTO-ST: NASA Prognostics Data Repository, "FEMTO Bearing Data Set" (`https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip`). The complete run-to-failure test trajectories (`Full_Test_Set`) are used.
- XJTU-SY: dataset page of the data providers (`https://biaowang.tech/xjtu-sy-bearing-datasets/`).

`feature_cache/` contains the features used in all analyses, so the notebooks can be re-run without the raw data (except the Bearing1_4 re-extraction cell in `tur04`).

## Running

The notebooks were run on Google Colab (Python 3, PyTorch, NumPy, pandas, SciPy, scikit-learn, Matplotlib). Training notebooks (`tur02`, `tur03`, `tur04`, `tur09`, `tur10`) used a single NVIDIA T4 GPU; the others run on a CPU. The notebooks expect the layout

```
<DRIVE_DIR>/feature_cache/            # this repository's feature_cache/
<DRIVE_DIR>/tur1/ … <DRIVE_DIR>/tur10/   # this repository's results/tur1 … results/tur10
```

with `DRIVE_DIR = /content/drive/MyDrive/dataset/bearing_rul/` by default; change `DRIVE_DIR` in the first cell for another location. The scripts run locally:

```
python supplementary_analyses.py --results results
python make_summary_figures.py
```

## License

[To be added after review.]
