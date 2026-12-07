# Statistical analysis — manuscript scope (15 outcomes)

Based on Manuscript_7 - new(2).docx, Outcome measures, Statistical analysis, Robustness and sensitivity analyses, Supplementary Results S1/S2 and Tables S1/S2.

From the repository root:

```sh
python -m pip install -r Code/3_Statistical_Analysis_Code/requirements.txt
python Code/3_Statistical_Analysis_Code/run_unified_full_analysis.py --verify-only
python Code/3_Statistical_Analysis_Code/run_unified_full_analysis.py
```

The first analysis command is input-only; the second runs the 15-outcome order-adjusted LMMs, planned contrasts, directional consistency, LOSO, IQR sensitivity and supplementary extreme-trial analyses. Internal Experiment_1 = manuscript Experiments 1 and 2 pooled for FDR; internal Experiment_2 = manuscript Experiment 3. Each outcome retains all 12 or 8 planned contrasts, respectively (180 and 120 reference records). The supplied data retain all 2,156 trials, original order covariates, 15 outcome values and QC metadata. Only the ROM columns, ROM contrast rows and unused alternative within-group FDR column were dropped. Input file names now end in `_15.csv`. Original numerical fitting and resampling functions are unchanged. LOSO remains available for all groups because both validation and original experiments are described in the supplied manuscript. Unreported baseline-block significance tests and internal comparison reports are not generated.

`extract_kinematic_metrics.py` exposes the original 15 outcome formulas as a single-trial extraction tool. Supply a compatible processed CSV (time, hand_speed_m_s, s_flex, e_flex) and chosen onset/offset seconds. The original source-matching and order-assignment pipeline is not reproduced by this utility. Example: `python Code/3_Statistical_Analysis_Code/extract_kinematic_metrics.py --input trial.csv --onset 1.0 --offset 2.0 --output metrics.csv`.

Limits: No model refits were performed during scope trimming. The reviewed-run QC metadata explicitly remains pending; the later automatic boundary-selection algorithm and full raw kinematic inputs are not supplied. The manuscript Methods also mentions auxiliary continuous mixed models and auxiliary LOSO sensitivity analyses, but the supplied S1/S2 results do not give separate estimates for those procedures. Keep historical scripts privately and resolve that Methods/results discrepancy before release; do not silently claim these unreported analyses are reproduced. Data-sharing approval and final manuscript/QC confirmation are required before public release.
