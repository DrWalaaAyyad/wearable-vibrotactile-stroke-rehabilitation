# Extreme-trial sensitivity analysis

This entry point runs only the unified extreme-trial analyses reported in Supplementary Results S1 and S2. It reuses `../3_Statistical_Analysis_Code/supplementary_extremes_unified.py` (numerical functions unchanged), with the Section 3 input metrics, dependency list, and QC metadata. No data or numerical implementation is duplicated. Internal experiment 1 refers to manuscript experiments 1 and 2 pooled; internal experiment 2 refers to manuscript experiment 3.

From the repository root, after installing Section 3 dependencies:

```sh
python Code/4_Extreme_Sensitivity_Analysis/run_extreme_sensitivity.py --verify-only
python Code/4_Extreme_Sensitivity_Analysis/run_extreme_sensitivity.py
```

The first command is optional and checks inputs only. The second generates GEE tables and participant-level bootstrap/permutation tables under `generated_results/`. Use `--source-run` and `--out-dir` to select alternative input and output locations. The study-specific cohort requirements and default 10,000 bootstrap and 10,000 permutation draws are preserved. BH-FDR is applied over six GEE comparisons separately for biceps and triceps, and over four participant-level resampling comparisons per muscle. GEE is unadjusted for experimental order. Existing source QC warnings are not resolved by this analysis.

The historical sensitivity scripts are not copied here: their primary GEE correction covers two rather than six tests, and their other auxiliary continuous-model and historical LOSO routines are not reproduced by this entry point. Keep those historical files privately; if any of those additional outputs are used in the final paper, archive the relevant methods explicitly. The earlier stacked comparison plotting script belongs to the figure review, not this module. The supplied manuscript describes six-test FDR and reports the unified GEE and participant-level resampling results. The revised Section 3 inputs contain 15 manuscript outcomes. Input-only checks were performed; models and reported numerical outputs were not rerun during packaging.

This note is temporary and can be consolidated into the repository-wide README at release.
