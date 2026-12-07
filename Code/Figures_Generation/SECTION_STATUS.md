# Manuscript figure generation — staging notes

Only Figures 1–5 and Supplementary Figures S3–S4 have computational plotting scripts in the supplied archive. The manuscript uses three experiments; the saved analysis tables retain their two internal folder numbers (source Experiment_1 = manuscript Experiments 1 and 2; source Experiment_2 = manuscript Experiment 3). No Moco plots, alternate LOSO-annotated figures, extra alignment QC plots, or triceps timing exploratory plots are included.

## Figures 2–5
From the repository root, after installing the dependencies from Section 3 (numpy, pandas, matplotlib and their dependencies):

```
python Code/Figures_Generation/Fig2_and_Fig4_Biceps.py
python Code/Figures_Generation/Fig3_Triceps_Experiment2.py
python Code/Figures_Generation/Fig5_Triceps_Experiment3.py
```
Uses the saved 15-outcome statistical inputs from Section 3 and boundary data from Section 2. The original plotted outcome selection, means/SDs and bracket policy (nominal P < 0.05, distinguishing FDR significance) are retained. No models are fitted. All three scripts passed input preflight and generated all four figures in a 150-dpi rendering test; default is 600 dpi. The generated plots were compared visually with the manuscript at thumbnail scale; not a pixel-identity check. Default output directories are under generated_results/. The source QC-pending status is not overridden.

## Figure 1
```
python Code/Figures_Generation/Fig1_Biceps_Timing.py --trace-root path/to/deidentified/6Hz_traces --timing-csv path/to/deidentified/bicep_onset_offset_with_vibration.csv
```
The 539-row trace manifest in Data/Figures_Generation was constructed by matching the original trial metrics and reviewed boundary tables one-to-one, checking identical selected motion file identities and reach intervals. It stores pseudonyms, selected take basenames, relative trace filenames, and the original trace SHA-256 for verification. The exact 6-Hz trace files are now included under Data/Processed_OpenCap/Experiment_1 (review content and sharing permissions before publication). The historical timing CSV requires subject (same IDs), muscle, condition, duration, trial, file_name and recorded absolute vib_start_s. Filenames must retain the original trial-number convention, without real names. Do not substitute nominal timing. The original timing matching, normalized curve computations and representative-trial selection are retained; subject IDs can affect exact tie ordering. Manifest/metric/segmentation input checks passed. The assembled repository passed the Figure 1 input-only check (539 speed profiles and 539 timing matches). Full rendering has not been checked.

## Supplementary Figures S3 and S4
```
python Code/Figures_Generation/Supplementary_Fig_S3.py --data-root path/to/deidentified/source_data
python Code/Figures_Generation/Supplementary_Fig_S4.py --data-root path/to/deidentified/source_data --timing-csv path/to/deidentified/bicep_onset_offset_with_vibration.csv
```
S3 uses recorded IMULogs/{bicep,tricep_both,combined}/subject*/... paired readings and trial events. Its roster checks passed for 1,256 + 900 trials. S4 is restricted to the exact manuscript example (subject1, Biceps 250 ms, trial 4, displayed shift 3.730 s). It uses historical processed OpenCap hand speed from opencap_data/bicep/subject1/, IMULogs/bicep/subject1/ and the recorded timing row with vib_start_s and vib_end_s. S4 uses the existing drawing and alignment calculation, not a new synchronization algorithm. Both scripts compile and accept CLI arguments. IMU signals and timing files are now supplied; full rendering has not been checked. The exact historical OpenCap trace for S4 is still missing/unconfirmed. Do not claim full reproduction or publish identifiable raw logs. Any public data release requires appropriate permission.

Figures 6–8 and Supplementary Figures S1–S2 are workflow/setup/device/control-system illustrations. No plotting sources for them were supplied. Retain the final original image files if sharing is permitted. The final repository README can consolidate these temporary notes.
