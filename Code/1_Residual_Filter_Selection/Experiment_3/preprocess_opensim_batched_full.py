#!/usr/bin/env python3
"""BATCHED, resumable, session-parallel OpenCap/OpenSim processing.

Uses the corrected pelvis coordinate conversion and the same Butterworth
filtering/output schema. The DIFFERENCE vs previous verified per-coordinate
pipeline is OpenSim state update: all coordinate values are set without
immediate constraint enforcement, then model.assemble(state) is called once
per frame, followed by setting coordinate speeds and realizing velocity.

Eight tested trials had max speed difference 3.9e-5 m/s; none of the 17
outcomes changed. Three other trials had exact numerical agreement. These
checks are encouraging but do not prove equivalence on the entire dataset.

IMPORTANT: Keep this output physically separate from prior Corrected_Exp2
files. Results must NOT be mixed in statistical analyses.

Usage: diagnostic helper; see the README.

Resumes from completed outputs, writes CSVs atomically; does not change raw
filenames or resolve original experimental trial/IMU numbering.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt

MODEL_NAME = "LaiUhlrich2022_scaled.osim"
JOINT_NAMES = {
    "s_flex": "arm_flex_r",
    "s_add": "arm_add_r",
    "s_rot": "arm_rot_r",
    "e_flex": "elbow_flex_r",
}
CSV_HEADER = [
    "time", "hand_speed_m_s", "hand_accel_m_s2", "hand_jerk_m_s3",
    "s_flex", "s_flex_v", "s_add", "s_add_v", "s_rot", "s_rot_v",
    "e_flex", "e_flex_v",
]


def motion_file_in_degrees(mot_path: Path) -> bool:
    value = None
    found_end = False
    with mot_path.open("r", encoding="utf-8-sig", errors="replace") as source:
        for line_number, line in enumerate(source, start=1):
            if line_number > 100:
                break
            match = re.match(r"\s*inDegrees\s*(?:=|\s)\s*(yes|no|true|false)\s*$", line, re.I)
            if match:
                value = match.group(1).lower() in {"yes", "true"}
            if line.strip().lower() == "endheader":
                found_end = True
                break
    if not found_end or value is None:
        raise ValueError(f"Cannot verify inDegrees or endheader in {mot_path}")
    return value


def filter_uniform(raw_times: np.ndarray, matrix: np.ndarray, cutoff=10.0, order=2):
    raw_times = np.asarray(raw_times, dtype=float)
    if len(raw_times) < 12 or not np.all(np.isfinite(raw_times)):
        raise ValueError("Not enough valid time samples for filtering")
    if np.any(np.diff(raw_times) <= 0):
        raise ValueError("MOT time stamps must be strictly increasing")
    dt = float(np.mean(np.diff(raw_times)))
    t_uniform = np.arange(raw_times[0], raw_times[-1], dt)
    matrix_uniform = interp1d(
        raw_times, matrix, axis=0, kind="linear", fill_value="extrapolate"
    )(t_uniform)
    fs = 1.0 / dt
    nyq = fs / 2.0
    if cutoff >= nyq:
        print(f"  WARNING: 10 Hz cutoff >= Nyquist {nyq:.2f} Hz; filter skipped", flush=True)
        return t_uniform, matrix_uniform
    b, a = butter(order, cutoff / nyq, btype="low")
    return t_uniform, filtfilt(b, a, matrix_uniform, axis=0)


def coordinate_values(values, motion_type: int, degrees: bool, mode: str):
    arr = np.asarray(values, dtype=float)
    if mode == "legacy_reproduced":
        return np.deg2rad(arr)  # Explicit reproduction of the legacy unit-conversion error.
    if motion_type == 1:
        return np.deg2rad(arr) if degrees else arr
    if motion_type == 2:
        return arr  # Pelvis translation is already in meters.
    raise ValueError(f"Unexpected motion type {motion_type}; coordinate needs review")


def calculate_trial(osim, model, mot_path: Path, mode: str, degrees: bool, cutoff: float = 10.0):
    """Compute corrected hand kinematics by setting coordinates in one batch.

    Note: this uses model.assemble(state) once per frame. It is not bitwise
    identical to the validated per-coordinate enforcement approach in all
    tested trials, so outputs MUST remain a separate provenance/dataset.
    """
    if mode != "processed_files_corrected":
        raise ValueError("Only corrected mode is supported by batch processing")
    raw_table = osim.TimeSeriesTable(str(mot_path))
    raw_times = np.asarray(list(raw_table.getIndependentColumn()), dtype=float)
    labels = list(raw_table.getColumnLabels())
    matrix = np.column_stack([
        [float(raw_table.getDependentColumn(lbl)[i])
         for i in range(raw_table.getDependentColumn(lbl).size())]
        for lbl in labels
    ])
    times, filtered = filter_uniform(raw_times, matrix, cutoff=cutoff, order=2)

    coord_set = model.getCoordinateSet()
    selected = [(coord_set.get(name), col)
                for col, name in enumerate(labels) if coord_set.contains(name)]
    if not selected:
        raise ValueError('No MOT coordinates match OpenSim model')
    missing = sorted(set(JOINT_NAMES.values()) - {c.getName() for c, _ in selected})
    if missing:
        raise ValueError(f'Missing required coordinates: {missing}')

    positions, velocities, motion_types = {}, {}, {}
    for coord, col in selected:
        name = coord.getName()
        kind = int(coord.getMotionType())
        motion_types[name] = kind
        pos = coordinate_values(filtered[:, col], kind, degrees, mode)
        positions[name] = pos
        velocities[name] = np.gradient(pos, times)

    state = model.initSystem()
    for coord, _ in selected:
        coord.setLocked(state, False)
    hand = model.getBodySet().get('hand_r')
    station = osim.Vec3(0, 0, 0)

    n = len(times)
    xyz_vel = np.empty((n, 3), dtype=float)
    for i in range(n):
        for coord, _ in selected:
            name = coord.getName()
            # EXPERIMENTAL CHANGE: do not enforce constraints for every coordinate.
            coord.setValue(state, float(positions[name][i]), False)

        # Official OpenSim recommended pattern when setting multiple coordinates.
        model.assemble(state)

        for coord, _ in selected:
            name = coord.getName()
            coord.setSpeedValue(state, float(velocities[name][i]))

        model.realizePosition(state)
        model.realizeVelocity(state)
        vec = hand.findStationVelocityInGround(state, station)
        xyz_vel[i, :] = [float(vec[0]), float(vec[1]), float(vec[2])]


    speed = np.linalg.norm(xyz_vel, axis=1)
    accel_xyz = np.column_stack([np.gradient(xyz_vel[:, k], times) for k in range(3)])
    accel = np.linalg.norm(accel_xyz, axis=1)
    jerk_xyz = np.column_stack([np.gradient(accel_xyz[:, k], times) for k in range(3)])
    jerk = np.linalg.norm(jerk_xyz, axis=1)

    rows = []
    for i, t in enumerate(times):
        row = [round(float(t), 3), round(float(speed[i]), 6),
               round(float(accel[i]), 6), round(float(jerk[i]), 6)]
        for abbrev in ('s_flex', 's_add', 's_rot', 'e_flex'):
            name = JOINT_NAMES[abbrev]
            if motion_types[name] != 1:
                raise ValueError(f'Expected a rotational joint: {name}')
            row.extend([round(float(np.rad2deg(positions[name][i])), 4),
                        round(float(np.rad2deg(velocities[name][i])), 4)])
        rows.append(row)
    return rows


def find_trial_model(mot: Path) -> Path:
    expected = mot.parent.parent / "Model" / MODEL_NAME
    if not expected.is_file():
        raise FileNotFoundError(f"Matching model missing for {mot}\nExpected: {expected}")
    return expected


def session_destination(session: Path, root: Path | None) -> str:
    """Keep previous session identity scheme, but save to a new Batched root."""
    label = str(session.relative_to(root)) if root and session.is_relative_to(root) else session.name
    clean_label = re.sub(r"[^a-zA-Z0-9_.-]", "_", label).strip("_") or "session"
    digest = hashlib.sha1(str(session.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{clean_label}_{digest}"


def output_paths(mot: Path, root: Path | None, out_root: Path, modes: list[str]):
    session = mot.parent.parent.parent
    directory = session_destination(session, root)
    return {mode: out_root / mode / directory / f"{mot.stem}.csv" for mode in modes}


def valid_completed_csv(path: Path) -> bool:
    """Lightweight guard against skipping an interrupted or empty CSV."""
    if not path.is_file() or path.stat().st_size < 100:
        return False
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            if next(reader, None) != CSV_HEADER:
                return False
            first = next(reader, None)
            if first is None or len(first) != len(CSV_HEADER):
                return False
            # Check final row is fully written. Existing outputs are ~400+ rows.
            count = 1
            last = first
            for row in reader:
                count += 1
                last = row
            if count < 12 or len(last) != len(CSV_HEADER):
                return False
            float(first[0]); float(last[0]); float(last[1])
            return True
    except (OSError, UnicodeError, ValueError, csv.Error):
        return False


def atomic_save_csv(path: Path, rows: list[list[float]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".partial.{os.getpid()}")
    try:
        with temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_HEADER)
            writer.writerows(rows)
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def process_session(session_files, root_text, out_text, modes, overwrite):
    """Worker handles one session at a time, loading its OpenSim model once."""
    import opensim as osim  # Import inside spawned Windows worker.

    root = Path(root_text) if root_text is not None else None
    out_root = Path(out_text)
    files = [Path(name) for name in session_files]
    results = []
    model = None
    model_path = None
    for mot in files:
        start = time.perf_counter()
        paths = output_paths(mot, root, out_root, modes)
        needed = [mode for mode in modes if overwrite or not valid_completed_csv(paths[mode])]
        if not needed:
            results.append((str(mot), "SKIPPED", ""))
            continue
        try:
            selected_model = find_trial_model(mot)
            if model is None or model_path != selected_model:
                model = osim.Model(str(selected_model))
                model_path = selected_model
                print(f"[MODEL] Loaded once: {selected_model}", flush=True)
            degrees = motion_file_in_degrees(mot)
            for mode in needed:
                rows = calculate_trial(osim, model, mot, mode, degrees)
                atomic_save_csv(paths[mode], rows)
                elapsed = time.perf_counter() - start
                print(f"[SAVED] {mot.name} | {mode} | {len(rows)} samples | {elapsed:.1f}s", flush=True)
            results.append((str(mot), "SAVED", ""))
        except Exception as exc:
            details = f"{type(exc).__name__}: {exc}"
            print(f"[FAILED] {mot}: {details}", flush=True)
            results.append((str(mot), "FAILED", details))
            # Do not allow a potentially compromised model to taint the next trial.
            model = None
            model_path = None
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--mot", type=Path, help="One original MOT file")
    source.add_argument("--root", type=Path, help="Raw dataset root (requires --all)")
    p.add_argument("--all", action="store_true", help="Required to process an entire root")
    p.add_argument("--mode", choices=["corrected"], default="corrected")
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--workers", type=int, default=1,
                   help="Independent Windows processes per session; begin with 2")
    p.add_argument("--overwrite", action="store_true",
                   help="Intentionally replace existing outputs (normally avoid)")
    p.add_argument("--report-only", action="store_true",
                   help="Inspect files and completed CSVs without running OpenSim")
    args = p.parse_args()

    if args.root is not None and not args.all:
        p.error("--root requires --all")
    if args.mot is not None and args.all:
        p.error("--all applies only to --root")
    if args.workers < 1 or args.workers > 16:
        p.error("--workers must be from 1 to 16")
    root = args.root.resolve() if args.root is not None else None
    if args.mot is not None:
        files = [args.mot.resolve()]
        if not files[0].is_file():
            p.error(f"MOT missing: {files[0]}")
        default_out = files[0].parent.parent.parent / "preprocessing_verification"
    else:
        if not root.is_dir():
            p.error(f"Dataset root not found: {root}")
        files = sorted(path for path in root.rglob("*.mot")
                       if path.parent.name.lower() == "kinematics"
                       and path.parent.parent.name.lower() == "opensimdata")
        default_out = root / "preprocessing_verification"
    out_root = args.output_root.resolve() if args.output_root else default_out.resolve()
    modes = ["processed_files_corrected"]
    if not files:
        raise SystemExit("No MOT files found; check root directory.")
    if "batched" not in out_root.name.casefold():
        p.error("For safety, --output-root must end in a folder containing 'Batched' ")
    if root is not None and (out_root == root or out_root in root.parents or root in out_root.parents):
        p.error("Batch output must not be placed inside the raw input root")

    # Refuse to write output into raw Kinematics or Model folders.
    if any(out_root == mot.parent or out_root == mot.parent.parent for mot in files):
        p.error("Output root must not be a raw Kinematics/OpenSimData folder")

    already = sum(all(valid_completed_csv(path) for path in output_paths(mot, root, out_root, modes).values())
                  for mot in files)
    sessions = defaultdict(list)
    for mot in files:
        sessions[mot.parent.parent.parent].append(str(mot))
    print(f"[INVENTORY] MOT files: {len(files)} | sessions: {len(sessions)} | "
          f"complete outputs: {already} | pending: {len(files) - already}", flush=True)
    print(f"[OUTPUT] {out_root}", flush=True)
    if args.report_only:
        return
    if args.workers > 1:
        print(f"[PARALLEL] {args.workers} independent OpenSim worker processes", flush=True)
    elif args.workers == 1:
        print("[SERIAL] Single process, one model load per session", flush=True)
    print("[IMPORTANT] Keep all other jobs targeting this output directory stopped.", flush=True)

    results = []
    tasks = [items for _, items in sorted(sessions.items(), key=lambda pair: str(pair[0]))]
    try:
        if args.workers == 1:
            for session_files in tasks:
                results.extend(process_session(session_files,
                                               str(root) if root else None,
                                               str(out_root), modes, args.overwrite))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                future_to_session = {
                    pool.submit(process_session, items,
                                str(root) if root else None,
                                str(out_root), modes, args.overwrite): items[0]
                    for items in tasks
                }
                for future in as_completed(future_to_session):
                    try:
                        results.extend(future.result())
                    except Exception as exc:
                        affected = next(items for items in tasks if items[0] == future_to_session[future])
                        details = f"Worker error: {type(exc).__name__}: {exc}"
                        print("[WORKER FAILED]", details, flush=True)
                        results.extend((mot, "FAILED", details) for mot in affected)
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Saved CSVs remain on disk; rerun to resume.", flush=True)
        raise SystemExit(130)

    saved = sum(status == "SAVED" for _, status, _ in results)
    skipped = sum(status == "SKIPPED" for _, status, _ in results)
    failed = [(mot, error) for mot, status, error in results if status == "FAILED"]
    print(f"[DONE] saved={saved}, skipped={skipped}, failed={len(failed)}, "
          f"total={len(files)}", flush=True)
    if failed:
        failure_csv = out_root / "preprocessing_failures.csv"
        failure_csv.parent.mkdir(parents=True, exist_ok=True)
        with failure_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["mot_file", "error"])
            writer.writerows(failed)
        print(f"[FAILURES] {failure_csv}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
