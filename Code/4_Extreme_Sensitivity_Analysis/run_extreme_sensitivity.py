#!/usr/bin/env python3
"""Run the study's unified supplementary extreme-trial analyses independently.

Uses the numerical implementation in Section 3 without refitting the primary
linear mixed-effects models. Internal experiment 1 = manuscript experiments 1
and 2 pooled; internal experiment 2 = manuscript experiment 3.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAT = HERE.parent / '3_Statistical_Analysis_Code'
DEFAULT_SOURCE = ROOT / 'Data' / '3_Statistical_Analysis_Code' / 'Reviewed_Run'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, default=DEFAULT_SOURCE,
                   help='Folder containing internal Experiment_1 and Experiment_2 inputs and QC JSON')
    p.add_argument('--out-dir', type=Path, help='New output directory; must not already exist')
    p.add_argument('--verify-only', '--preflight', action='store_true',
                   help='Check input schema and analysis cohorts; no models or output files')
    p.add_argument('--bootstrap-repeats', type=int, default=10000)
    args = p.parse_args()
    if args.bootstrap_repeats < 1000:
        p.error('--bootstrap-repeats must be at least 1000')
    sys.path.insert(0, str(STAT))
    import run_unified_full_analysis as primary
    import supplementary_extremes_unified as ext
    source = args.source_run.expanduser().resolve()
    qc = primary.qccheck(source)
    loaded = {exp: primary.read_trials(source, exp) for exp in (1, 2)}
    print('[QC classification]', qc['classification'])
    for label, exp, target, reference in ext.BICEPS + ext.TRICEPS:
        d = loaded[exp][0]
        t = d.loc[d.Condition.isin([target, reference])]
        counts = t.groupby(['Subject', 'Condition']).size().unstack()
        if len(counts) != 9 or counts.shape[1] != 2 or counts.isna().any().any():
            raise ValueError(f'{label}: incomplete paired cohort')
        if 'ResamplingOrder' in d.columns:
            ranks = d[['Subject','ResamplingOrder']].drop_duplicates()
            if ranks.Subject.duplicated().any() or ranks.ResamplingOrder.isna().any() or ranks.ResamplingOrder.duplicated().any():
                raise ValueError(f'Internal experiment {exp}: invalid ResamplingOrder')
        print(f'[INPUT] {label}: {len(t)} trials, {len(counts)} participants')
    if args.verify_only:
        print('[PREFLIGHT COMPLETE] No statistical models fitted or result files written.')
        return
    out = (args.out_dir or HERE / 'generated_results' / f'Extreme_Sensitivity_{datetime.now():%Y%m%d_%H%M%S_%f}').expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    audit = {'status': 'INCOMPLETE', 'source_QC_classification': qc['classification'],
             'source_QC': qc, 'bootstrap_repeats': args.bootstrap_repeats,
             'permutation_repeats': 10000,
             'implementation_sha256': hashlib.sha256(Path(ext.__file__).read_bytes()).hexdigest(),
             'source_file_hashes': {f'Experiment_{exp}': primary.sha256(pair[1]) for exp, pair in loaded.items()}}
    manifest = out / '00_Extreme_Sensitivity_Provenance.json'
    manifest.write_text(json.dumps(audit, indent=2), encoding='utf-8')
    ext.run(loaded, out, n_boot=args.bootstrap_repeats)
    audit['status'] = 'COMPUTATION_COMPLETE_SOURCE_QC_UNCHANGED'
    manifest.write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print('[COMPLETE]', out)


if __name__ == '__main__':
    main()
