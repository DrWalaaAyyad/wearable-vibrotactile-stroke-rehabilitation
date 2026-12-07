"""Load fixed, de-identified trial selections; source paths are supplied locally."""
from pathlib import Path
import pandas as pd
import re
KEY = ['Subject', 'Condition', 'Trial']
COLS = KEY + ['Selected_MOT', 'OpenSim_model']
REPO = Path(__file__).resolve().parents[3]

def load_sources(manifest, selection, expected_n, expected_subjects, subset=False):
    d = pd.read_csv(manifest, dtype={'Subject': str, 'Condition': str})
    expected = pd.read_csv(selection)
    if not set(COLS).issubset(d.columns):
        raise ValueError('Source manifest must contain: ' + ', '.join(COLS))
    d = d[COLS].copy()
    if d.isna().any().any() or d.duplicated(KEY).any():
        raise ValueError('Missing fields or duplicate trial identities in source manifest')
    if not d.Subject.str.fullmatch(r'subject(?:[1-9]|1[0-7])').all():
        raise ValueError('Use de-identified study IDs, not names')
    numeric = pd.to_numeric(d.Trial, errors='raise')
    if not (numeric > 0).all() or not (numeric % 1 == 0).all():
        raise ValueError('Trial IDs must be positive integers')
    d.Trial = numeric.astype(int)
    keys = set(map(tuple, d[KEY].to_numpy()))
    wanted = set(map(tuple, expected[KEY].to_numpy()))
    if len(d) != expected_n or d.Subject.nunique() != expected_subjects or (not keys.issubset(wanted) if subset else keys != wanted):
        raise ValueError('Source manifest differs from the fixed trial roster')
    for col in ['Selected_MOT', 'OpenSim_model']:
        d[col] = d[col].map(lambda x: str((Path(manifest).resolve().parent / str(x)).resolve()))
    if d.Selected_MOT.duplicated().any():
        raise ValueError('Same motion file assigned to multiple trial identities')
    return d.sort_values(KEY).reset_index(drop=True)

def check_output(out, sample):
    out = Path(out).resolve()
    if out == REPO or REPO in out.parents or out in REPO.parents:
        raise ValueError('Use a dedicated output directory outside the GitHub repository; outputs contain private paths')
    for value in sample.Selected_MOT.tolist() + sample.OpenSim_model.tolist():
        p = Path(value).resolve()
        if out == p.parent or out in p.parents or p.parent in out.parents:
            raise ValueError('Output directory must be separate from the source recordings')
    return out
