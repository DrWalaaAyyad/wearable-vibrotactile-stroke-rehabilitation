# Movement segmentation — staging status

This module is provisional, not a complete reconstruction of the final segmentation pipeline.

- `movement_segmentation.py` is the portable version of the original `csvgen.py` basic 10% peak-speed method. It expects one folder per pseudonymous participant and trial CSV files with `time`, `s_flex`, `hand_speed_m_s`. It does not implement later position/hold-phase gating, offset extension or crossing recovery present in the supplied boundary tables.
- `apply_manual_corrections.py` is a portable adaptation of the manual interval update. The three corrections are already included in the provided tables; do not apply them again for statistical analysis. The original optional private source hash/time-grid check is not included.
- `Data/2_Onset_Offset/` contains pseudonymized copies of the two supplied boundary tables (1,256 and 900 trials). All selected and proposed boundary values and QC indicators are retained. Private filenames, paths, hashes and review IDs are omitted; name-bearing method labels are neutralized. Participant IDs are consistent with Section 1. `Experiment` preserves the legacy 1/2 grouping, while `Manuscript_Experiment` uses the manuscript's 1/2/3 grouping.
- The source tables include pending boundary review (1,255 and 897 trials) and provenance review (6 and 900 trials). These flags are not proof that boundaries are incorrect, but no QC sign-off is established here. All 2,156 selected boundary pairs match the supplied statistical input tables; independent confirmation of final manuscript analysis provenance is still pending.
- Still needed for end-to-end reproduction: the later v2/v3 boundary detection code and full batch metric-extraction/source-matching pipeline, and confirmation of the final input version. A standalone single-trial metric extractor is included in Section 3. Raw motion and identifying manifests are not included. Public release is subject to consent and IRB/data-sharing approval.

Example for the basic automatic method (requires compatible processed kinematic time series):

```sh
python Code/2_Onset_Offset/movement_segmentation.py --input-dir path/to/kinematics --output path/to/automatic_boundaries.csv
```

The manual correction utility is optional and accepts the later boundary-table schema, not the basic script's output directly. Merge this status note into the main repository README when the final pipeline is established.
