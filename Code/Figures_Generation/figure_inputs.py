"""Shared repository input paths for figure reproduction; no model refitting."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
RUN_REL = Path("Data/3_Statistical_Analysis_Code/Reviewed_Run")
TRIAL_FILE = "01_all_trial_metrics_15.csv"

def boundary_path(root, exp):
    branch = {1: "Experiments_1_and_2", 2: "Experiment_3"}[exp]
    return root / "Data" / "2_Onset_Offset" / branch / "02_Onset_Offset_ALL_TRIALS.csv"

def read_boundaries(root, exp):
    return pd.read_csv(boundary_path(root, exp), low_memory=False).rename(columns={"Trial":"Analysis_trial", "selected_onset_s":"Onset_s", "selected_offset_s":"Offset_s"})
