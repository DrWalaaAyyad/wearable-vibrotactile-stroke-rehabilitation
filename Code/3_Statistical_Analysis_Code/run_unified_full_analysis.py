#!/usr/bin/env python3
"""Unified ForwardReach Experiment 1 + Experiment 2 statistical analysis.

This script uses the included unified_stat_core.py, which reproduces the
reviewed random-intercept, order-adjusted LMM and planned-contrast math.
Every experiment uses the same rules:
  * Primary: one order-adjusted trial-level LMM per metric and analysis group.
  * BH-FDR: ALL planned comparisons within metric and experiment, not across
    metrics. Exp1: 3 Biceps + 6 Triceps + 3 matched-muscle = 12. Exp2: 8.
  * Participant support: number whose condition mean A-B has the same sign
    as the full-model estimated A-B (ties do not count).
  * LOSO: refit all affected analysis groups when one participant is removed,
    reapply the IDENTICAL experiment-wide BH-FDR family, and retain the contrast
    only when adjusted P < .05 and effect direction matches the full model.
    Exp1: 9 Biceps folds, 9 Triceps folds, 5 shared-muscle folds;
    Exp2: 9 participants, each removed from the complete five-condition model.
  * Outlier sensitivity: subject/condition 1.5xIQR-based flagging, omitted only
    from separate sensitivity refits (NOT from primary fits).
  * Supplementary GEE + participant sign-flip/bootstraps: separate GEE modules
    on prespecified Biceps and Triceps extreme-reach definitions.

Read-only source: reviewed-run Experiment_1/2/01_all_trial_metrics_15.csv.
Metric extraction and boundary QC remain separate steps.
This code DOES NOT certify movement segmentation / source provenance as final.

Requires in same folder: unified_stat_core.py (reviewed-compatible model implementation)
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

try:
    import unified_stat_core as core
except ImportError as exc:
    raise SystemExit("Missing unified_stat_core.py; extract all files from the ZIP together.") from exc

ROOT = Path(__file__).resolve().parents[2]
SOURCE_REL = Path("Data/3_Statistical_Analysis_Code/Reviewed_Run")
METRICS = [m[-1] for m in core.METRICS]
LABELS = {m[-1]: m[1] for m in core.METRICS}
E1 = list(core.E1)
E2 = list(core.E2)


def sha256(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def assert_or_fail(cond, message):
    if not bool(cond):
        raise ValueError(message)


def parse_args():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--root', type=Path, default=ROOT)
    a.add_argument('--source-run', type=Path, help='Exact existing reviewed Results/Run_* folder')
    a.add_argument('--out-dir', type=Path, help='New nonexisting output folder')
    a.add_argument('--verify-only', action='store_true')
    a.add_argument('--metrics', nargs='+', choices=METRICS,
                   help='For exploratory tests only; default is all 15 manuscript metrics')
    a.add_argument('--skip-loso', action='store_true')
    a.add_argument('--skip-sensitivity', action='store_true')
    a.add_argument('--skip-extreme', action='store_true')
    a.add_argument('--bootstrap-repeats', type=int, default=10000)
    return a.parse_args()


def read_trials(source_run, exp):
    f = source_run / f'Experiment_{exp}' / '01_all_trial_metrics_15.csv'
    assert_or_fail(f.is_file(), f'Missing input: {f}')
    t = pd.read_csv(f, low_memory=False)
    needed = {'Experiment', 'Subject', 'Condition', 'Trial', 'OrderZ'} | set(METRICS)
    assert_or_fail(needed <= set(t), f'Exp{exp}: missing columns {sorted(needed-set(t))}')
    expected_n = 1256 if exp == 1 else 900
    assert_or_fail(len(t) == expected_n, f'Exp{exp}: expected {expected_n} rows, got {len(t)}')
    assert_or_fail(t.Experiment.astype(int).eq(exp).all(), f'Exp{exp}: mixed experiment labels')
    assert_or_fail(not t.duplicated(['Subject', 'Condition', 'Trial']).any(), 'Duplicate trial IDs')
    t['Subject'] = t.Subject.astype(str).str.strip()
    t['Condition'] = t.Condition.astype(str).str.strip()
    assert_or_fail(set(t.Condition) == set(E1 if exp == 1 else E2), f'Exp{exp}: wrong conditions')
    for k in METRICS + ['OrderZ']:
        t[k] = pd.to_numeric(t[k], errors='coerce')
    assert_or_fail(np.isfinite(t[METRICS+['OrderZ']].to_numpy(dtype=float)).all(),
                   f'Exp{exp}: nonfinite metrics/OrderZ in data')
    assert_or_fail(t.Subject.nunique() == (13 if exp == 1 else 9),
                   f'Exp{exp}: unexpected total distinct participant count')
    if exp == 2:
        c = t.groupby(['Subject', 'Condition']).size()
        assert_or_fail(len(c) == 45 and c.eq(20).all(),
                       'Exp2: not exactly 20 trials per subject-condition')
    return t, f


def groups_for(exp):
    families = core.exp1_families() if exp == 1 else core.exp2_families()
    assert_or_fail(len(families) == (3 if exp == 1 else 1),
                   f'Unexpected number of model groups in Experiment {exp}')
    expected = {'Exp1_Biceps_9':3, 'Exp1_Triceps_9':6, 'Exp1_MatchedMuscle_5':3} if exp == 1 else {'Exp2_All_9':8}
    actual = {x['group']:len(x['pairs']) for x in families}
    assert_or_fail(actual == expected, f'Unexpected planned families: {actual}')
    return families


def qccheck(run):
    p = run / '00_REVIEWED_BOUNDARIES_QC_PENDING.json'
    assert_or_fail(p.is_file(), f'Missing reviewed-run QC metadata: {p}')
    qc = json.loads(p.read_text(encoding='utf-8'))
    assert_or_fail('classification' in qc, 'Missing QC classification')
    return qc


def safe_fit(df, family, metric):
    # Original order-adjusted mixed-model code; outcome standardized internally,
    # random intercept by participant; planned contrasts in original physical units.
    rows, info = core.contrasts_for_group(df, family, metric, True)
    assert_or_fail(len(rows) == len(family['pairs']), 'Incomplete model contrasts')
    assert_or_fail(info['converged'] and info['order_adjusted'], 'Unadjusted/unconverged LMM')
    return rows, info


def fdr_by_outcome_and_experiment(rows, exp):
    """ONE shared primary BH rule for every model and LOSO iteration."""
    t = pd.DataFrame(rows).copy()
    assert_or_fail(not t.empty and t['p_raw'].notna().all(), 'Missing P values')
    t['p_adj'] = np.nan
    for metric, group in t.groupby('metric_key'):
        ids = group.index
        t.loc[ids, 'p_adj'] = multipletests(t.loc[ids, 'p_raw'].to_numpy(float),
                                          method='fdr_bh')[1]
    t['FDR_scope'] = 'BH across all planned contrasts within metric and experiment'
    t['significant_raw'] = t.p_raw < 0.05
    t['significant_FDR'] = t.p_adj < 0.05
    t['nominal_only'] = t.significant_raw & ~t.significant_FDR
    t['model_order_adjusted'] = True
    t['experiment'] = exp
    return t


def primary_models(trials, families, metrics, exp):
    contrast_rows, diag_rows = [], []
    for key in metrics:
        for family in families:
            name = family['group']
            g = core.group_data(trials, family)
            print(f'[PRIMARY Exp{exp}] {key} / {name}', flush=True)
            cr, diag = safe_fit(g, family, key)
            contrast_rows.extend(cr)
            diag_rows.append({'metric_key':key, 'analysis_group':name, **diag})
    t = fdr_by_outcome_and_experiment(contrast_rows, exp)
    expected_pairs = 12 if exp == 1 else 8
    assert_or_fail(all(len(t.loc[t.metric_key.eq(k)]) == expected_pairs for k in metrics),
                   'Unexpected number of planned contrasts in primary results')
    return t, pd.DataFrame(diag_rows)


def support_details(trials, families, contrasts):
    out=[]
    for family in families:
        sub = core.group_data(trials, family)
        name = family['group']
        part = contrasts.loc[contrasts.analysis_group.eq(name)]
        for key in part.metric_key.unique():
            means = sub.groupby(['Subject', 'Condition'], observed=True)[key].mean().unstack()
            for r in part.loc[part.metric_key.eq(key)].itertuples():
                diff = means[r.condition_A] - means[r.condition_B]
                for subject, v in diff.dropna().items():
                    effect = float(r.estimate_A_minus_B)
                    out.append({'metric_key':key, 'analysis_group':name,
                                'contrast':r.contrast, 'Subject':subject,
                                'subject_difference_A_minus_B':float(v),
                                'supports_model_direction':bool(np.sign(v) == np.sign(effect))})
    t = pd.DataFrame(out)
    summary = t.groupby(['metric_key', 'analysis_group', 'contrast'], as_index=False).agg(
        subjects=('Subject','nunique'), supporting=('supports_model_direction','sum'))
    summary['opposing_or_tied'] = summary.subjects - summary.supporting
    summary['percent_supporting'] = 100 * summary.supporting / summary.subjects
    return t, summary


def loso_refit_all_groups_once(trials, families, metric, excluded, full_contrasts, exp):
    """Refit every affected group, then BH-adjust the whole metric's family.

    When an excluded participant is NOT in a group, its original result is
    retained exactly. This is equivalent to refitting that unchanged group.
    """
    new_rows = []
    subset = trials[trials.Subject.ne(excluded)]
    for family in families:
        name = family['group']
        population = set(trials.loc[trials.Condition.isin(family['conditions']), 'Subject'])
        if family['subjects'] is not None:
            population &= set(family['subjects'])
        if excluded not in population:
            old = full_contrasts.loc[full_contrasts.analysis_group.eq(name) &
                                     full_contrasts.metric_key.eq(metric)]
            new_rows.extend(old.to_dict('records'))
            continue
        filtered = subset[subset.Condition.isin(family['conditions'])].copy()
        if family['subjects'] is not None:
            filtered = filtered[filtered.Subject.isin(family['subjects'])]
        vals, _ = safe_fit(filtered, family, metric)
        new_rows.extend(vals)
    t = fdr_by_outcome_and_experiment(new_rows, exp)
    n = 12 if exp == 1 else 8
    assert_or_fail(len(t) == n, f'Wrong FDR family size after excluding {excluded}: {len(t)}')
    return t


def loso_models(trials, families, metrics, exp, full):
    detail=[]
    for key in metrics:
        full_metric=full.loc[full.metric_key.eq(key)]
        full_lookup=full_metric.set_index(['analysis_group', 'contrast'])
        # Compute each distinct exclusion once, reusing the resulting refits
        # for biceps/triceps/shared groups containing that individual.
        for excluded in sorted(trials.Subject.unique()):
            relevant = [f for f in families if excluded in set(
                trials.loc[trials.Condition.isin(f['conditions']), 'Subject'])
                and (f['subjects'] is None or excluded in set(f['subjects']))]
            if not relevant:
                continue
            print(f'[LOSO Exp{exp}] {key} minus participant {excluded}', flush=True)
            try:
                corrected = loso_refit_all_groups_once(trials, families, key, excluded,
                                                       full_metric, exp)
                mapped = corrected.set_index(['analysis_group','contrast'])
                for family in relevant:
                    for a, b in family['pairs']:
                        contrast = f'{a} vs {b}'
                        x = mapped.loc[(family['group'],contrast)]
                        old = full_lookup.loc[(family['group'],contrast)]
                        same = np.sign(float(x.estimate_A_minus_B)) == np.sign(float(old.estimate_A_minus_B))
                        detail.append({'metric_key':key, 'analysis_group':family['group'],
                            'condition_A':a, 'condition_B':b, 'contrast':contrast,
                            'left_out_subject':excluded,
                            'full_estimate':float(old.estimate_A_minus_B),
                            'full_p_adj':float(old.p_adj),
                            'loso_estimate':float(x.estimate_A_minus_B),
                            'loso_p_raw':float(x.p_raw), 'loso_p_adj':float(x.p_adj),
                            'direction_consistent':bool(same),
                            'loso_significant_FDR':bool(x.p_adj < .05),
                            'loso_retains_FDR_and_direction':bool(x.p_adj < .05 and same),
                            'loso_fit_ok':True, 'error':''})
            except Exception as exc:
                print(f'[LOSO ERROR] Exp{exp} {key} {excluded}: {exc}', flush=True)
                for family in relevant:
                    for a,b in family['pairs']:
                        name=f'{a} vs {b}'
                        orig=full_lookup.loc[(family['group'],name)]
                        detail.append({'metric_key':key, 'analysis_group':family['group'],
                            'condition_A':a,'condition_B':b,'contrast':name,
                            'left_out_subject':excluded,
                            'full_estimate':float(orig.estimate_A_minus_B),
                            'full_p_adj':float(orig.p_adj),
                            'loso_estimate':np.nan,'loso_p_raw':np.nan,'loso_p_adj':np.nan,
                            'direction_consistent':False,'loso_significant_FDR':False,
                            'loso_retains_FDR_and_direction':False,'loso_fit_ok':False,
                            'error':str(exc)[:300]})
    d = pd.DataFrame(detail)
    summary=[]
    for (key, name, contrast), chunk in d.groupby(['metric_key','analysis_group','contrast']):
        good = chunk.loc[chunk.loso_fit_ok.astype(bool)].copy()
        o = full.loc[full.metric_key.eq(key) & full.analysis_group.eq(name) &
                     full.contrast.eq(contrast)].iloc[0]
        expected = len(set(trials.loc[trials.Condition.isin(next(
            f['conditions'] for f in families if f['group'] == name)), 'Subject']))
        if name == 'Exp1_MatchedMuscle_5': expected=5
        summary.append({'metric_key':key,'analysis_group':name,'contrast':contrast,
            'condition_A':o.condition_A,'condition_B':o.condition_B,
            'full_estimate':float(o.estimate_A_minus_B),
            'full_p_raw':float(o.p_raw), 'full_p_adj':float(o.p_adj),
            'full_significant_FDR':bool(o.p_adj < 0.05),
            'LOSO_attempts':expected,
            'LOSO_fit_successes':len(good),
            'LOSO_fit_failures':len(chunk)-len(good),
            'LOSO_nominal_p_below_0_05_count':int((good.loso_p_raw < .05).sum()),
            'LOSO_FDR_p_below_0_05_count':int((good.loso_p_adj < .05).sum()),
            'LOSO_direction_consistent_count':int(good.direction_consistent.sum()),
            'LOSO_FDR_retained_direction_count':int(good.loso_retains_FDR_and_direction.sum()),
            'LOSO_sign_flip_count':int((~good.direction_consistent.astype(bool)).sum()),
            'LOSO_min_estimate':good.loso_estimate.min(),
            'LOSO_max_estimate':good.loso_estimate.max()})
    s=pd.DataFrame(summary)
    # Exact desired fold counts: 9/9/5 in Exp1, 9 in Exp2.
    assert_or_fail(all(d.groupby(['metric_key','analysis_group','contrast']).size().values ==
                       s.set_index(['metric_key','analysis_group','contrast']).loc[
                         d.groupby(['metric_key','analysis_group','contrast']).size().index,
                         'LOSO_attempts'].values), 'LOSO fold count incorrect')
    return d,s


def make_sensitivity(trials, families, metrics, exp, primary):
    original = trials.copy()
    sens = original.copy()
    flags=[]
    for (subject, condition), block in original.groupby(['Subject','Condition']):
        for key in metrics:
            vals = block[key].dropna()
            q1, q3 = vals.quantile([.25,.75]); iqr = q3-q1
            if not np.isfinite(iqr) or iqr <= 1e-12:
                continue
            lo,hi=q1-1.5*iqr,q3+1.5*iqr
            ix = block.index[(block[key]<lo)|(block[key]>hi)]
            for i in ix:
                flags.append({'Subject':subject,'Condition':condition,
                              'Trial':int(original.loc[i,'Trial']),
                              'metric_key':key,'value':float(original.loc[i,key]),
                              'lower':lo,'upper':hi})
            sens.loc[ix, key] = np.nan
    rows=[]
    for key in metrics:
        for family in families:
            g = core.group_data(sens, family)
            print(f'[SENS Exp{exp}] {key}/{family["group"]}',flush=True)
            c,_=safe_fit(g,family,key)
            rows.extend(c)
    s=fdr_by_outcome_and_experiment(rows,exp)
    join=['metric_key','analysis_group','contrast']
    comp = primary[join+['estimate_A_minus_B','p_raw','p_adj','significant_FDR']].merge(
        s[join+['estimate_A_minus_B','p_raw','p_adj','significant_FDR']],
        on=join,how='inner',validate='one_to_one',suffixes=('_primary','_sensitivity'))
    assert_or_fail(len(comp)==len(primary), 'Sensitivity comparisons do not match primary')
    comp['same_effect_direction']=(np.sign(comp.estimate_A_minus_B_primary)==
                                   np.sign(comp.estimate_A_minus_B_sensitivity))
    comp['same_FDR_status']=comp.significant_FDR_primary.eq(comp.significant_FDR_sensitivity)
    return pd.DataFrame(flags), s, comp


def condition_summaries(trials, families, metrics):
    rows=[]
    for family in families:
        g = core.group_data(trials, family)
        for k in metrics:
            per_subject = g.groupby(['Subject','Condition'], observed=True)[k].mean().reset_index()
            for cond, chunk in per_subject.groupby('Condition', observed=True):
                vals = chunk[k].to_numpy(float)
                rows.append({'analysis_group':family['group'],'metric_key':k,'Condition':str(cond),
                    'n_subjects':len(vals),'n_trials':int(g.loc[g.Condition.eq(cond),k].count()),
                    'mean_subject_means':np.mean(vals),'SD_across_subject_means':np.std(vals,ddof=1)})
    return pd.DataFrame(rows)


def save_experiment(out_root, exp, trials, data_file, primary, diagnostics,
                    support_detail, support_summary, descriptive,
                    loso_detail, loso_summary, flagged, sensitivity, sens_comp):
    folder=out_root/f'Experiment_{exp}'
    folder.mkdir(parents=True,exist_ok=True)
    # Preserve the exact reviewed trial input for standalone reproducibility of
    # visual comparison reports. The original remains untouched.
    shutil.copy2(data_file, folder/'01_all_trial_metrics_15.csv')
    primary.to_csv(folder/'23_order_contrasts.csv',index=False)
    diagnostics.to_csv(folder/'24_order_LMM_diagnostics.csv',index=False)
    support_detail.to_csv(folder/'09_subject_direction_consistency.csv',index=False)
    support_summary.to_csv(folder/'12_subject_consistency_summary.csv',index=False)
    descriptive.to_csv(folder/'04_descriptive_statistics_recomputed.csv',index=False)
    if loso_summary is not None:
        if exp == 1: fname='32_LOSO_Summary.csv'
        else: fname='32_LOSO_Summary_Exp2.csv'
        loso_detail.to_csv(folder/'31_LOSO_Detail.csv',index=False)
        loso_summary.to_csv(folder/fname,index=False)
    if sensitivity is not None:
        flagged.to_csv(folder/'14_outliers_metric_only_not_excluded_primary.csv',index=False)
        sensitivity.to_csv(folder/'16_outlier_omitted_sensitivity_contrasts.csv',index=False)
        sens_comp.to_csv(folder/'19_primary_vs_sensitivity.csv',index=False)
    return folder


def verify_old_contrasts(source_run, exp, new):
    """Fail if primary model no longer reproduces original reviewed-run results."""
    p=source_run/f'Experiment_{exp}'/'23_order_contrasts.csv'
    assert_or_fail(p.is_file(),f'Missing source primary contrasts: {p}')
    old=pd.read_csv(p,low_memory=False)
    join=['metric_key','analysis_group','contrast']
    merged=new.merge(old[join+['estimate_A_minus_B','p_raw','p_adj']],
        on=join,how='left',validate='one_to_one',suffixes=('_recomputed','_reference'))
    assert_or_fail(merged['p_raw_reference'].notna().all(),f'Exp{exp}: missing primary reference contrasts')
    for fld in ['estimate_A_minus_B','p_raw','p_adj']:
        a=merged[fld+'_recomputed'].to_numpy(float)
        b=merged[fld+'_reference'].to_numpy(float)
        diff=np.abs(a-b)
        # The fitting solver may produce very small environment-dependent
        # variation. Reject meaningful discrepancies instead of concealing them.
        tol=1e-4 if fld=='estimate_A_minus_B' else 1e-4
        assert_or_fail(np.all(diff <= tol),
            f'Exp{exp}: refitted {fld} differs from reviewed primary run; '
            f'max difference={np.max(diff):.6g}; stop and inspect before publishing')
    return {'max_abs_effect_difference':float(np.max(abs(
        merged.estimate_A_minus_B_recomputed-merged.estimate_A_minus_B_reference))),
        'max_abs_p_raw_difference':float(np.max(abs(merged.p_raw_recomputed-merged.p_raw_reference))),
        'max_abs_p_adj_difference':float(np.max(abs(merged.p_adj_recomputed-merged.p_adj_reference)))}



def run_extremes(source, out, n_boot):
    try:
        import supplementary_extremes_unified as ext
    except ImportError as exc:
        raise RuntimeError('Missing supplementary_extremes_unified.py') from exc
    ext.run(source,out,n_boot=n_boot)


def main():
    args=parse_args()
    metrics=args.metrics or METRICS
    assert_or_fail(args.bootstrap_repeats>=1000,'Bootstrap repeats must be >=1000')
    source=(args.source_run or args.root/SOURCE_REL).expanduser().resolve()
    assert_or_fail(source.is_dir(),f'Missing reviewed run: {source}')
    qc=qccheck(source)
    groups={exp:groups_for(exp) for exp in (1,2)}
    loaded={exp:read_trials(source,exp) for exp in (1,2)}
    print('[VERIFIED SOURCE]',source)
    print('[QC classification]',qc['classification'])
    print('[FDR] BH within outcome and experiment (12 Exp1, 8 Exp2 contrasts)')
    print('[LOSO] FDR + effect-direction retention in both experiments')
    for exp in (1,2):
        d=loaded[exp][0]
        print(f'[Exp{exp}] {len(d)} trials, {d.Subject.nunique()} unique participants, {len(metrics)} metrics')
        for family in groups[exp]:
            core.group_data(d,family)   # check each group against original design
    if args.verify_only:
        print('[PREFLIGHT COMPLETE] No models fitted or files written')
        return
    out=(args.out_dir or args.root/'Code'/'3_Statistical_Analysis_Code'/'generated_results'/f'UNIFIED_FDR_LOSO_Run_{datetime.now():%Y%m%d_%H%M%S}').expanduser().resolve()
    assert_or_fail(not out.exists(),f'Refusing to overwrite existing output folder: {out}')
    out.mkdir(parents=True)
    audit={'source_run':str(source),'QC_classification':qc['classification'],
           'QC_is_pending':('PENDING' in qc['classification']),
           'fdr_scope':'BH across all planned contrasts within each outcome and experiment',
           'support':'participant condition means A-B, direction same as full LMM estimate, ties excluded',
           'loso':'BH re-applied to entire metric/experiment, adjusted P<0.05 and original effect direction',
           'exp1_loso_folds':'9 biceps / 9 triceps / 5 shared',
           'exp2_loso_folds':9,'metrics':metrics,
           'source_file_hashes':{f'Experiment_{i}':sha256(loaded[i][1]) for i in [1,2]},
           'reference_comparison':{}}
    try:
        for exp in (1,2):
            trials,input_file=loaded[exp]
            families=groups[exp]
            primary, diagnostic=primary_models(trials,families,metrics,exp)
            check=verify_old_contrasts(source,exp,primary)
            audit['reference_comparison'][str(exp)]=check
            print(f'[VALIDATED Exp{exp}] Primary estimates, raw P and BH P_adj reproduce reference; {check}')
            sup_detail,sup_summary=support_details(trials,families,primary)
            desc=condition_summaries(trials,families,metrics)
            if args.skip_loso:
                loso_detail=loso_summary=None
            else:
                loso_detail,loso_summary=loso_models(trials,families,metrics,exp,primary)
                if loso_summary.LOSO_fit_failures.gt(0).any():
                    raise RuntimeError(f'Experiment {exp}: LOSO fit failures. Review data; review before using the results.')
            if args.skip_sensitivity:
                flagged=sensitivity=sens_comp=None
            else:
                flagged,sensitivity,sens_comp=make_sensitivity(trials,families,metrics,exp,primary)
            save_experiment(out,exp,trials,input_file,primary,diagnostic,sup_detail,sup_summary,
                            desc,loso_detail,loso_summary,flagged,sensitivity,sens_comp)
        if not args.skip_extreme and set(metrics)==set(METRICS):
            run_extremes(loaded,out,args.bootstrap_repeats)
        (out/'00_Unified_Analysis_Provenance.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
        print('[COMPLETE]',out)
    except Exception:
        (out/'00_INCOMPLETE_README.txt').write_text(
            'ANALYSIS FAILED/INCOMPLETE. Do not use this output for the manuscript.\n'+traceback.format_exc(),
            encoding='utf-8')
        raise

if __name__=='__main__':
    main()
