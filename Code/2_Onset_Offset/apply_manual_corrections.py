#!/usr/bin/env python3
"""Apply externally supplied reviewed intervals to a boundary table.
Portable adaptation of the study's three-interval correction step, not an
automatic segmenter. The packaged boundary tables already include the edits.
This tool does not certify QC or check source-motion sample grids.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ["Experiment", "Subject", "Condition", "Trial"]
ON, OFF = "selected_onset_s", "selected_offset_s"
SOURCE = "USER_OPENCAP_REVIEWED_INTERVAL_V1"

def apply_corrections(table, corrections):
    table = table.copy()
    for df, required in [(table, KEYS + [ON, OFF]),
                         (corrections, KEYS + ["reviewed_onset_s", "reviewed_offset_s"])]:
        if not set(required).issubset(df):
            raise ValueError(f"Missing fields: {set(required)-set(df)}")
        if df.duplicated(KEYS).any():
            raise ValueError("Duplicate trial identities")
    for c in (ON, OFF):
        table[c] = pd.to_numeric(table[c], errors="raise")
    if not np.isfinite(table[[ON, OFF]].to_numpy()).all() or not (table[OFF] > table[ON]).all():
        raise ValueError("Invalid input movement intervals")
    changed = 0
    for r in corrections.to_dict("records"):
        mask = np.logical_and.reduce([table[k].eq(r[k]) for k in KEYS])
        if mask.sum() != 1:
            raise ValueError("Correction must match exactly one trial")
        i = table.index[mask][0]
        onset, offset = float(r["reviewed_onset_s"]), float(r["reviewed_offset_s"])
        if not np.isfinite([onset, offset]).all() or offset <= onset:
            raise ValueError("Invalid correction interval")
        if table.at[i, ON] == onset and table.at[i, OFF] == offset:
            continue
        if str(table.loc[i].get("boundary_pair_user_confirmed", "")).lower() in ("true", "1", "yes"):
            raise ValueError("Refusing to override a confirmed pair")
        for k, v in {ON: onset, OFF: offset, "selected_duration_s": round(offset-onset, 6),
                     "selected_boundary_source": SOURCE,
                     "manual_status": "USER_REVIEWED_FORWARD_INTERVAL_PRECISION_PENDING",
                     "boundary_pair_user_confirmed": False, "boundary_review_pending": True,
                     "review_priority": "HIGH"}.items():
            table.at[i, k] = v
        if "flags" in table:
            old = str(table.at[i, "flags"]).strip(";")
            table.at[i, "flags"] = ";".join(dict.fromkeys(x for x in (old.split(";") + [
                "RETURN_SELECTION_REPLACED_WITH_USER_REVIEWED_FORWARD_INTERVAL",
                "PRECISE_BOUNDARY_QC_PENDING"]) if x))
        changed += 1
    return table, changed

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--corrections", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Output exists; refusing to overwrite")
    table, changed = apply_corrections(pd.read_csv(a.input, keep_default_na=False),
                                       pd.read_csv(a.corrections, keep_default_na=False))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.output, index=False)
    print(f"{len(table)} rows; {changed} intervals changed. QC not certified.")

if __name__ == "__main__":
    main()
