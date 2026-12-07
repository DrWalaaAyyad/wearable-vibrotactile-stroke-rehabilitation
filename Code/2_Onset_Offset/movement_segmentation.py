"""Detect forward-reaching onset and offset from processed kinematic CSV files.

Run with:
    python movement_segmentation.py --input-dir path/to/kinematics --output path/to/onset_offset.csv

Input: one folder per de-identified participant, containing trial CSVs
with time (seconds), s_flex, and hand_speed_m_s columns.
Trial filenames: subject_muscle_condition_duration_trial.csv or
subject_baseline_trial.csv. Use pseudonymous participant identifiers in
both folder and file names before sharing outputs.

The original peak search, threshold, fallback behavior and rounding are
preserved. Output contains automatic boundaries, not manual QC corrections.
"""
import argparse
import pandas as pd
from pathlib import Path


#variables
#threshold percentage of peak speed to
ONSET_OFFSET_THRESHOLD = 0.10
#check 0.5 seconds after first time to avoid transient peaks that occur at beginnign of movement
MIN_PEAK_TIME = 0.5


#function to parse  each of these conditions from original file name structure: name_muscle_condition_duration_trial.csv
def parse_filename_details(filename):
    stem = Path(filename).stem
    parts = stem.split("_")

    if len(parts) == 5:
        muscle, condition, duration_str, trial_str = parts[1], parts[2], parts[3], parts[4]
        try:
            duration = int(duration_str)
        except ValueError:
            duration = None
    elif len(parts) == 3 or (len(parts) >= 2 and parts[1].lower() == "baseline"):
        muscle = "baseline"
        condition = "baseline"
        duration = ""
        trial_str = parts[-1]
    else:
        return None

    try:
        trial_num = int(trial_str)
    except ValueError:
        trial_num = 999

    return {
        "muscle": muscle,
        "condition": condition,
        "duration": duration,
        "trial": trial_num
    }


#find peak speed (only check up to max shoulder flexion to avoid grabbing peak speed from the reach return)
def find_peak_hand_speed(df):
    max_s_flex_idx = df["s_flex"].idxmax()
    df_reach = df.loc[:max_s_flex_idx]
    t_start = df_reach["time"].iloc[0]
    df_after = df_reach[df_reach["time"] >= t_start + MIN_PEAK_TIME]
    if not df_after.empty:
        df_reach = df_after

    peak_idx = df_reach["hand_speed_m_s"].idxmax()
    return peak_idx, df_reach.loc[peak_idx, "hand_speed_m_s"], df_reach.loc[peak_idx, "time"]


#find onset and offset based on 10% peak speed thresholds
def find_onset_offset(df, peak_idx, peak_speed):
    cutoff = ONSET_OFFSET_THRESHOLD * peak_speed
    before_peak = df.loc[:peak_idx]
    below = before_peak[before_peak["hand_speed_m_s"] < cutoff]
    onset_idx = below.index[-1] + 1 if not below.empty else before_peak.index[0]

    after_peak = df.loc[peak_idx:]
    above = after_peak[after_peak["hand_speed_m_s"] <= cutoff]
    offset_idx = above.index[0] if not above.empty else peak_idx
    return onset_idx, offset_idx

#run main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path,
                        help="Directory containing participant folders")
    parser.add_argument("--output", required=True, type=Path,
                        help="Output CSV file (not a directory)")
    args = parser.parse_args()
    root = args.input_dir
    if not root.is_dir():
        parser.error(f"Input directory not found: {root}")
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a CSV filename")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    #iterate through subject folder names
    subject_folders = [f for f in sorted(root.iterdir()) if f.is_dir()]

    all_csv_rows = []

    #read every subject's csv file which contains opencap kinematics data (hand speed, joint angles/angular velocity )
    for folder in subject_folders:
        subject_name = folder.name
        csv_files = sorted(folder.glob("*.csv"))

        entries = []

        for csv_path in csv_files:
            details = parse_filename_details(csv_path.name)
            if details is None:
                print(f"Skipping (unrecognized filename pattern): {csv_path.name}")
                continue

            try:
                df = pd.read_csv(csv_path)

                peak_idx, peak_speed, peak_time = find_peak_hand_speed(df)
                ons_idx, off_idx = find_onset_offset(df, peak_idx, peak_speed)

                entries.append({
                    "csv_path": csv_path,
                    "subject": subject_name,
                    "muscle": details["muscle"],
                    "condition": details["condition"],
                    "duration": details["duration"],
                    "trial": details["trial"],
                    "ons_t": df.loc[ons_idx, "time"],
                    "off_t": df.loc[off_idx, "time"],
                    "dur_s": df.loc[off_idx, "time"] - df.loc[ons_idx, "time"],
                    "peak_t": peak_time,
                    "peak_v": peak_speed
                })
            except Exception as e:
                print(f"Error processing {csv_path.name}: {e}")

        if not entries:
            print(f"No valid files found for {subject_name}, skipping.")
            continue

        #sort by condition
        entries.sort(key=lambda e: (e["muscle"], e["condition"], e["duration"] if e["duration"] != "" else 0, e["trial"]))

        for e in entries:
            all_csv_rows.append({
                "subject": e["subject"],
                "muscle": e["muscle"],
                "condition": e["condition"],
                "duration": e["duration"],
                "trial": e["trial"],
                "file_name": e["csv_path"].name,
                "onset_s": round(e["ons_t"], 3),
                "offset_s": round(e["off_t"], 3),
                "duration_s": round(e["dur_s"], 3),
                "peak_speed_ms": round(e["peak_v"], 3),
                "peak_speed_time_s": round(e["peak_t"], 3)
            })

    #place final CSV file to output directory
    if not all_csv_rows:
        raise SystemExit("No trial results generated; check input files.")
    pd.DataFrame(all_csv_rows).to_csv(args.output, index=False)
    print(f"Saved {len(all_csv_rows)} trials to {args.output}")


if __name__ == "__main__":
    main()