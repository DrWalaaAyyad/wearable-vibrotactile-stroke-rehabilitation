#plots gyro and hand speed extracted from mot file to check aligment of two signals. 
#plots the vibration start and end times from the CSV as a yellow shade
#confirms that vibration start and end times align with expected timing. 

#libraires
import os
import argparse
import json
import re
import glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

CONDITIONS = ["maxsuperearly", "superearly", "early", "late"]

MUSCLE_TOKENS = {
    "triceps": ("tricep", "triceps"),
    "biceps":  ("bicep", "biceps"),
    "both":    ("both",),
}

PLOTS_PER_PAGE = 1

#chnage this to True if you need to diagnose a missmatch between IMU log and openccap mot file 
VERBOSE_MATCHING = False


def vprint(*args, **kwargs):
    if VERBOSE_MATCHING:
        print(*args, **kwargs)


# matches muscle token exactly, used for the mot filename
def muscle_key_for_token(token):
    t = token.lower()
    for key, variants in MUSCLE_TOKENS.items():
        if t in variants:
            return key
    return None


# matches muscle token as a substring, used for IMU filenames like readings_name_early_bicep_dur150_...
def muscle_key_from_filename(filename):
    fname = filename.lower()
    for key, variants in MUSCLE_TOKENS.items():
        for v in variants:
            if v in fname:
                return key
    return None


# finds which condition token is present in a folder/file name
def normalize_condition(token):
    t = token.lower()
    for c in CONDITIONS:
        if c in t:
            return c
    return None


#helper function

def duration_from_dirname(name):
    parts = name.split("_")
    if parts and parts[-1].isdigit():
        return int(parts[-1])
    return None


def duration_from_imu_filename(suffix):
    m = re.search(r"dur(\d+)", suffix.lower())
    if m:
        return int(m.group(1))
    return None


# pulls muscle, condition, duration, trial out of a mot filename
def parse_mot_filename(path):
    stem = Path(path).stem
    parts = stem.split("_")
    if len(parts) != 5:
        return None
    _, muscle_raw, condition_raw, duration_raw, trial_raw = parts

    muscle = muscle_key_for_token(muscle_raw)
    condition = normalize_condition(condition_raw)
    if muscle is None or condition is None:
        return None

    try:
        duration = int(duration_raw)
    except ValueError:
        duration = None

    try:
        trial = int(trial_raw)
    except ValueError:
        trial = None

    return {"muscle": muscle, "condition": condition, "duration": duration,
            "trial": trial, "path": path}


# converts hh:mm:ss timestamp string to seconds
def ts_to_sec(ts):
    h, m, s = str(ts).split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


# finds the subject/condition folder for a given subject, condition, and duration. returns None if not found
def find_imu_condition_dir(imu_root, subject_name, condition, duration):
    subject_dir = None
    target = subject_name.lower()
    for name in os.listdir(imu_root):
        full = os.path.join(imu_root, name)
        if not os.path.isdir(full):
            continue
        name_lower = name.lower()
        if name_lower == target or (
            name_lower.startswith(target) and
            (len(name_lower) == len(target) or not name_lower[len(target)].isdigit())
        ):
            subject_dir = full
            break
    if subject_dir is None:
        return None

    candidates = []
    for name in os.listdir(subject_dir):
        full = os.path.join(subject_dir, name)
        if os.path.isdir(full) and normalize_condition(name) == condition:
            candidates.append((name, full))

    if not candidates:
        return None

    exact = [full for name, full in candidates if duration_from_dirname(name) == duration]
    if exact:
        return exact[0]

    untagged = [full for name, full in candidates if duration_from_dirname(name) is None]
    if untagged:
        return untagged[0]

    vprint(f"    [imu dir] \u2717 '{condition}' dirs found but none matched dur={duration}: "
           f"{[name for name, _ in candidates]}")
    return None


# loads the raw imu trial data (unshifted, still on imu clock) for one muscle/duration/trial
def load_imu_trial(condition_dir, muscle, duration, trial_num):
    all_readings = glob.glob(os.path.join(condition_dir, "readings_*.csv"))
    all_trials = glob.glob(os.path.join(condition_dir, "trials_*.csv"))

    def suffix(p, prefix):
        return os.path.basename(p)[len(prefix):]

    readings_by_suffix = {suffix(p, "readings_"): p for p in all_readings}
    trials_by_suffix = {suffix(p, "trials_"): p for p in all_trials}

    def matches(suf):
        if muscle_key_from_filename(suf) != muscle:
            return False
        file_dur = duration_from_imu_filename(suf)
        if duration is not None and file_dur is not None and file_dur != duration:
            return False
        return True

    paired_suffixes = [
        suf for suf in readings_by_suffix
        if suf in trials_by_suffix and matches(suf)
    ]
    if not paired_suffixes:
        return None

    readings_paths = [readings_by_suffix[s] for s in paired_suffixes]
    trials_paths = [trials_by_suffix[s] for s in paired_suffixes]

    readings = pd.concat([pd.read_csv(p) for p in readings_paths], ignore_index=True)
    trials = pd.concat([pd.read_csv(p) for p in trials_paths], ignore_index=True)

    # coerce trial/gyro to numeric so bad rows drop out instead of crashing later
    readings["trial"] = pd.to_numeric(readings["trial"], errors="coerce")
    readings["gyro"] = pd.to_numeric(readings["gyro"], errors="coerce")
    trials["trial"] = pd.to_numeric(trials["trial"], errors="coerce")
    readings = readings.dropna(subset=["trial", "gyro"])

    g = readings[readings["trial"] == trial_num].copy()
    t_row = trials[trials["trial"] == trial_num]
    if g.empty or t_row.empty:
        return None
    t_row = t_row.iloc[0]

    g["t_abs"] = g["python_ts"].apply(ts_to_sec)
    detected_sec = ts_to_sec(t_row["reach_detected_ts"])
    vib_start_sec = ts_to_sec(t_row["vibration_started_ts"])

    g["t_norm"] = g["t_abs"] - detected_sec
    g["t_norm"] = pd.to_numeric(g["t_norm"], errors="coerce")
    g = g.dropna(subset=["t_norm"])

    return {
        "g": g.sort_values("t_norm").reset_index(drop=True),
        "vib_start_raw": vib_start_sec - detected_sec,
    }


# draws one hand speed + gyro panel using the shift backed out from vib_start_s
def draw_panel(ax1, mot_df, g, shift, vib_start_s, vib_end_s, mot_info, subject_name, onset_s, offset_s, fontsize=8):
    ax2 = ax1.twinx()

    mot_t = mot_df["time"].values
    imu_t_aligned = g["t_norm"].values + shift

    l1, = ax1.plot(mot_t, mot_df["hand_speed_m_s"].values, color="black", linewidth=1.2, label="hand speed")
    l2, = ax2.plot(imu_t_aligned, g["gyro"].values, color="mediumvioletred", linewidth=1.0, alpha=0.85, label="gyro")

    v0 = ax1.axvline(onset_s, color="red", linestyle="--", linewidth=1.6, alpha=0.85, zorder=3, label="onset")
    v1 = ax1.axvline(offset_s, color="grey", linestyle="-", linewidth=1.0, alpha=0.85, zorder=3, label="offset")
    vspan = ax2.axvspan(vib_start_s, vib_end_s, color="orange", alpha=0.15, label="aligned vibration")

    ax1.axhline(0, color="grey", lw=0.5)
    ax1.set_ylabel("Hand speed (m/s)", color="black", fontsize=fontsize)
    ax2.set_ylabel("Gyro magnitude", color="mediumvioletred", fontsize=fontsize)
    ax1.tick_params(axis="y", labelcolor="black", labelsize=fontsize - 1)
    ax2.tick_params(axis="y", labelcolor="mediumvioletred", labelsize=fontsize - 1)
    ax1.tick_params(axis="x", labelsize=fontsize - 1)
    ax1.set_xlabel("Time (s) - OpenCap clock", fontsize=fontsize)

    # Legacy condition names are retained internally only for locating source files.
    label_map = {'maxsuperearly': '100 ms', 'superearly': '250 ms',
                 'early': '330 ms', 'late': '480 ms'}
    timing_label = label_map.get(mot_info['condition'], mot_info['condition'])
    title = (f"{subject_name} | Biceps {timing_label} | Trial {mot_info['trial']} "
             f"| IMU shift {shift:.3f} s")
    ax1.set_title(title, fontsize=fontsize)

    handles = [l1, l2, v0, v1, vspan]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, fontsize=fontsize - 2, loc="upper left",
               handlelength=1.2, labelspacing=0.3, borderpad=0.4, framealpha=0.7)



from figure_inputs import ROOT, RUN_REL, read_boundaries, TRIAL_FILE

def main():
    p=argparse.ArgumentParser(description="Supplementary Fig. S4: subject1, Biceps 250 ms, trial 4 only")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--data-root",type=Path,required=True,help="Anonymized legacy opencap_data and IMULogs directory")
    p.add_argument("--timing-csv",type=Path,required=True,help="Anonymized original biceps onset/offset with vibration CSV")
    p.add_argument("--output",type=Path,default=ROOT/"generated_results/Supplementary_Fig_S4.tiff")
    p.add_argument("--dpi",type=int,default=600)
    args=p.parse_args()
    sid,condition,trial="subject1","Biceps 250 ms",4
    m=pd.read_csv(args.root/RUN_REL/"Experiment_1"/TRIAL_FILE)
    b=read_boundaries(args.root,1).rename(columns={"Analysis_trial":"Trial"})
    def one(d):
        r=d[(d.Subject==sid)&(d.Condition==condition)&(d.Trial==trial)]
        if len(r)!=1: raise ValueError("Expected exact manuscript example trial")
        return r.iloc[0]
    row=one(m); bound=one(b)
    if not np.allclose([row.Onset_s,row.Offset_s],[bound.Onset_s,bound.Offset_s],atol=1e-6,rtol=0): raise ValueError("Boundary mismatch")
    t=pd.read_csv(args.timing_csv)
    t=t[(t.subject==sid)&(t.condition.str.lower()=="superearly")&(pd.to_numeric(t.trial)==trial)&(pd.to_numeric(t.duration)==150)]
    if len(t)!=1: raise ValueError("Expected one recorded timing row for the example")
    t=t.iloc[0]; vs,ve=float(t.vib_start_s),float(t.vib_end_s)
    if not np.isfinite([vs,ve]).all() or ve<=vs: raise ValueError("Invalid recorded vibration window")
    name=Path(str(t.file_name)).name
    processed=args.data_root/"opencap_data/bicep"/sid/name
    info=parse_mot_filename(processed)
    if info is None or info["trial"]!=trial or info["condition"]!="superearly" or info["muscle"]!="biceps" or info["duration"]!=150: raise ValueError("Wrong processed trial")
    folder=find_imu_condition_dir(str(args.data_root/"IMULogs/bicep"),sid,info["condition"],info["duration"])
    if folder is None: raise FileNotFoundError("IMU condition folder not found")
    imu=load_imu_trial(folder,info["muscle"],info["duration"],trial)
    if imu is None: raise ValueError("Missing original IMU event/trace")
    mot=pd.read_csv(processed,usecols=["time","hand_speed_m_s"]).apply(pd.to_numeric,errors="coerce").dropna().sort_values("time").drop_duplicates("time")
    shift=vs-float(imu["vib_start_raw"])
    if abs(shift-3.730)>0.00051: raise ValueError(f"IMU shift {shift:.6f} does not match manuscript example (3.730 s)")
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(1,1,figsize=(10.5,5.5))
    draw_panel(ax,mot,imu["g"],shift,vs,ve,info,sid,float(row.Onset_s),float(row.Offset_s),fontsize=10)
    plt.tight_layout();fig.savefig(args.output,dpi=args.dpi,bbox_inches="tight");plt.close(fig)
    print("Saved",args.output)

if __name__=="__main__": main()
