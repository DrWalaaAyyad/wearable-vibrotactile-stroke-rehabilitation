# Residual filter selection

This module accompanies the study of vibrotactile stimulation timing and reaching kinematics. It includes a standalone reproduction of the reported cutoff estimates using saved trial-level residuals, and the original raw-motion calculation methods adapted to use fixed pseudonymized trial selections and user-supplied source paths.

## Quick reproduction (no OpenSim required)

From the repository root, with Python, NumPy and pandas installed:

```bash
python Code/1_Residual_Filter_Selection/reproduce_cutoff_estimates.py
```

The script reads the data under `Data/1_Residual_Filter_Selection/` and writes `generated_results/` beside itself. This output directory is generated locally and does not need to be committed.

| Manuscript experiment(s) | Trials | Participants | Group cutoff (Hz) |
|---|---:|---:|---:|
| Experiments 1 and 2 (pooled) | 126 | 13 | 5.675089997328 |
| Experiment 3 | 90 | 9 | 5.693224645594 |

The reported estimates are 5.68 and 5.69 Hz, supporting a common 6-Hz cutoff. The regression diagnostic is not a ground-truth optimal filter.

The algorithm computes medians across selected trials within participant-condition cells, medians across conditions within participants, then medians across participants. A linear fit on frequencies >=10 Hz is extrapolated to zero frequency; the first crossing with the group residual curve is linearly interpolated. The original fit checks and 2–15 Hz grid are retained. No new trial selection is performed.

## Raw-motion calculation (optional)

See [RAW_MOTION_DIAGNOSTICS.md](RAW_MOTION_DIAGNOSTICS.md) for the OpenSim-based scripts, inputs and instructions. These scripts require original MOT recordings and matching scaled OpenSim models, which are not included in this package. The original source-path manifests and raw outputs remain private. The 10-Hz diagnostic helper is not the final full-cohort 6-Hz preprocessing pipeline.

## Verification status

The saved-residual reproduction was run successfully on the study computer. The adapted raw-motion residual scripts were also executed locally using the original source files, yielding 126 and 90 valid trials and group cutoff estimates matching those above to displayed precision. Individual raw residual values have not all been compared. The optional 6-versus-10-Hz diagnostic's 27-trial roster matches the archived selection, but the diagnostic has not been rerun or numerically revalidated in this package.

Exact historical software versions are not yet confirmed. Public sharing of the derived inputs is subject to institutional and participant-consent requirements.
