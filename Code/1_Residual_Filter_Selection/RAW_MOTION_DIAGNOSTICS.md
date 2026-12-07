# Raw-motion residual diagnostics (optional)

The existing `reproduce_cutoff_estimates.py` reproduces the two reported cutoff estimates from archived residuals without OpenSim. These additional scripts document the original MOT-to-residual calculations. They require access to the corresponding original motion recordings and scaled OpenSim models; those inputs are not supplied here. Access and sharing depend on institutional approval and participant consent.

- `Experiments_1_and_2/residual_analysis.py`: pooled original biceps/triceps, fixed 126 trials, 13 participants.
- `Experiment_3/residual_analysis.py`: fixed 90 trials, 9 participants.
- `Experiment_3/final_filter_validation.py`: separate 6-vs-10-Hz diagnostic requiring a confirmed 27-trial roster (one baseline, biceps and triceps trial per participant).
- Each folder contains its original OpenSim helper. These helpers use 10 Hz by default; they are **not** the final manuscript 6-Hz full-cohort preprocessing pipeline.

Original numerical functions (uniform-grid interpolation, coordinate-unit conversion, second-order forward/reverse Butterworth filtering, 10-Hz reference window, 3D position RMS residual, subject aggregation, and regression cutoff estimate) are retained. Input selection is changed to load the exact archived trial identities rather than re-running the random sample after anonymization. The raw inventory discovery and legacy name-based exceptions are replaced by explicit source manifests. This does not rerun or independently verify the original inventory reconciliation.

## Requirements
Python with NumPy, pandas, SciPy, matplotlib and a compatible OpenSim Python API installation. Exact historical package versions have not been verified. Run with the OpenSim environment used for the original analyses.

## Input manifest
Supply a local CSV **outside the repository** with columns `Subject,Condition,Trial,Selected_MOT,OpenSim_model`. The first three columns must match the archived `Data/1_Residual_Filter_Selection/<group>/selected_trials.csv` exactly for each residual analysis. Use the originally selected motion file and matching model, not a substitute take. Paths may be absolute or relative to the manifest directory. Preserve original trial IDs, including numbering exceptions. A 27-trial validation manifest must match `Data/1_Residual_Filter_Selection/Experiment_3/selected_27_filter_validation_trials.csv` (the archived 27-trial roster, with paths removed) and be a subset of the 90-trial roster. The existing script checks subset membership, trial count and participant count; the caller must also match the exact 27 identities to the supplied roster. Do not publish manifests with identifying paths.

## Running
From the repository root (replace local paths with your own):

```powershell
python Code/1_Residual_Filter_Selection/Experiments_1_and_2/residual_analysis.py --manifest "<private_sources.csv>" --out "<private_output_folder>" --preflight
python Code/1_Residual_Filter_Selection/Experiment_3/residual_analysis.py --manifest "<private_sources.csv>" --out "<private_output_folder>" --preflight
```

Check the preflight counts (126/126 and 90/90). Remove `--preflight` and add `--limit 3 --workers 1` for a pilot; remove `--limit 3` for a full run. Keep each group's output directory separate and new. These scripts write raw source paths into diagnostic outputs, so the outputs must stay outside the repository unless independently de-identified. The output checks deliberately reject destinations within the repository or raw source folders. Use `final_filter_validation.py` with the same `--manifest`, `--out`, and `--preflight` arguments only after confirming the original 27 selected trials.

Expected full residual estimates: 5.675089997328 and 5.693224645594 Hz. The archived residual reproduction and the adapted raw OpenSim residual scripts were executed successfully on the study computer. All 126 and 90 selected trials were valid and both group estimates matched the archived values to displayed precision. Individual residual values have not all been compared. The optional 6-vs-10-Hz diagnostic has not been rerun in this package. The diagnostic 6-vs-10-Hz validation is distinct from the final preprocessing pipeline.
