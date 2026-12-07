#!/usr/bin/env python3
"""Consistent, exploratory GEE and participant sensitivity analysis for S1 and S2.

Both experiments use the same mechanics for triceps 100 vs 330 ms, with the
75th / 80th / 90th percentiles of pooled peak-to-end durations.
Biceps Experiment 2 uses the corresponding LOWER tail of peak speed at
25th / 20th / 10th percentiles, comparing 100 ms to baseline and 330 ms.
BH-FDR: all six GEE comparisons within each distinct scientific analysis.
Paired permutation tests (10,000 sign flips) and subject-level bootstrap
intervals (10,000 resamples) use matching methods for both experiments.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


BICEPS = [('Exp2_Biceps100_vs_Baseline',2,'Biceps 100 ms','Baseline'),
          ('Exp2_Biceps100_vs_330',2,'Biceps 100 ms','Biceps 330 ms')]
TRICEPS = [('Exp1_Triceps330_vs_100',1,'Triceps 330 ms','Triceps 100 ms'),
           ('Exp2_Triceps330_vs_100',2,'Triceps 330 ms','Triceps 100 ms')]


def pformat(p):
    return '<0.0001' if p < .0001 else f'{p:.4f}'


def exact_gee(d, target, reference):
    tmp=d.copy()
    tmp['Target'] = tmp.Condition.eq(target).astype(int)
    if tmp['Extreme'].nunique() != 2:
        raise RuntimeError('Binary classification has no variation; cannot fit GEE')
    model=smf.gee('Extreme ~ Target',groups='Subject',data=tmp,
                  family=sm.families.Binomial(),cov_struct=sm.cov_struct.Exchangeable())
    with np.errstate(all='ignore'):
        res=model.fit()
    assert np.isfinite(float(res.params['Target']))
    est=float(res.params['Target'])
    ci=res.conf_int().loc['Target']
    return np.exp(est), np.exp(float(ci.iloc[0])), np.exp(float(ci.iloc[1])), float(res.pvalues['Target'])


def one_threshold(data, exp, label, target, reference, metric, percentile, extreme_high):
    t=data.loc[data.Condition.isin([target, reference]),['Subject','Condition','Trial',metric]].copy()
    if t.Subject.nunique()!=9:
        raise ValueError(f'{label} missing participants')
    tbl=t.groupby(['Subject','Condition']).size().unstack()
    if len(tbl)!=9 or tbl.isna().any().any():
        raise ValueError(f'{label}: missing subject-condition cells')
    limit=t.groupby('Subject')[metric].quantile(percentile/100.)
    t['threshold']=t.Subject.map(limit)
    t['Extreme']=(t[metric]>t.threshold).astype(int) if extreme_high else (t[metric]<t.threshold).astype(int)
    odds, lo, hi, raw = exact_gee(t,target,reference)
    desc=t.groupby('Condition').Extreme.agg(['sum','count','mean'])
    bysub=t.groupby(['Subject','Condition']).Extreme.mean().unstack()
    support=int((bysub[target]>bysub[reference]).sum())
    ties=int((bysub[target]==bysub[reference]).sum())
    return {'analysis': 'S2_Triceps' if extreme_high else 'S1_Biceps',
            'comparison':label,'experiment':exp,'metric_key':metric,'threshold_percentile':percentile,
            'target':target, 'reference':reference,
            'target_extremes':int(desc.loc[target,'sum']),
            'target_total':int(desc.loc[target,'count']),
            'target_percent':100*float(desc.loc[target,'mean']),
            'reference_extremes':int(desc.loc[reference,'sum']),
            'reference_total':int(desc.loc[reference,'count']),
            'reference_percent':100*float(desc.loc[reference,'mean']),
            'OR_target_vs_reference':float(odds),'OR_CI95_low':float(lo),'OR_CI95_high':float(hi),
            'p_raw':float(raw),'support_nine':support,'ties_nine':ties},t


def perm_and_bootstrap(diff,n_boot,seed):
    vals=np.asarray(diff,dtype=float)
    n=len(vals)
    if n!=9 or not np.isfinite(vals).all():
        raise ValueError('Robustness analysis expects nine finite paired differences')
    obs=float(vals.mean())
    rng=np.random.default_rng(seed)
    signs=rng.choice([-1.,1.],size=(10000,n),replace=True)
    perm=np.mean(signs*vals[None,:],axis=1)
    p=(np.sum(abs(perm)>=abs(obs))+1)/(len(perm)+1)
    bootstrap_indexes=rng.integers(0,n,size=(n_boot,n))
    boot=vals[bootstrap_indexes].mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    return obs,float(lo),float(hi),float(p)


def robust_group(data, key, target, reference, metric, tail_percentile, seed, n_boot):
    d=data.loc[data.Condition.isin([target,reference]),['Subject','Condition',metric]].copy()
    mean_tab=d.groupby(['Subject','Condition'])[metric].mean().unstack()
    quant_tab=d.groupby(['Subject','Condition'])[metric].quantile(tail_percentile/100.).unstack()
    # Preserve the original participant ordering for seeded Monte Carlo draws
    # when the de-identified input includes the corresponding numeric ordinal.
    if 'ResamplingOrder' in data.columns:
        ranks = data[['Subject','ResamplingOrder']].drop_duplicates()
        if ranks.Subject.duplicated().any() or ranks.ResamplingOrder.isna().any() or ranks.ResamplingOrder.duplicated().any():
            raise ValueError('ResamplingOrder must be a unique, nonmissing ordinal per participant')
        order = ranks.set_index('Subject').loc[mean_tab.index].sort_values('ResamplingOrder').index
        mean_tab = mean_tab.reindex(order)
        quant_tab = quant_tab.reindex(order)
    out=[]
    for typ,t in [('mean',mean_tab),('subject_percentile',quant_tab)]:
        diff=t[target]-t[reference]
        m,l,h,p=perm_and_bootstrap(diff,n_boot,seed)
        out.append({'comparison':key,'analysis_type':typ,'metric_key':metric,
                    'percentile':(tail_percentile if typ=='subject_percentile' else np.nan),
                    'target':target,'reference':reference,'n_subjects':len(diff),
                    'mean_paired_difference':m,'bootstrap_CI95_low':l,
                    'bootstrap_CI95_high':h,'p_raw':p})
    return out


def run(loaded,out_root,n_boot=10000):
    output=Path(out_root)/'Supplementary_Extreme_Analyses';output.mkdir(parents=True,exist_ok=True)
    tables={}
    for analysis,comparisons,metric,percentiles,high in [
        ('S1_Biceps',BICEPS,'peak_speed',[25,20,10],False),
        ('S2_Triceps',TRICEPS,'peak_end_duration',[75,80,90],True)]:
        g=[];r=[]
        for index,(label,exp,target,reference) in enumerate(comparisons):
            data=loaded[exp][0]
            for percentile in percentiles:
                row,_=one_threshold(data,exp,label,target,reference,metric,percentile,high)
                g.append(row)
            r.extend(robust_group(data,label,target,reference,metric,
                                  75 if high else 25,20261015+exp+index,n_boot))
        gee=pd.DataFrame(g)
        gee['p_adj']=multipletests(gee['p_raw'],method='fdr_bh')[1]
        robust=pd.DataFrame(r)
        robust['p_adj']=multipletests(robust.p_raw,method='fdr_bh')[1]
        gee.to_csv(output/f'{analysis}_GEE_all_thresholds_FDR.csv',index=False)
        robust.to_csv(output/f'{analysis}_Subject_bootstrap_permutation_FDR.csv',index=False)
        print(f'[{analysis}] {len(gee)} GEE contrasts and {len(robust)} participant analyses. Tables saved.',flush=True)
        tables[analysis]=(gee,robust)
    return tables

if __name__ == '__main__':
    raise SystemExit('Run this module using run_unified_full_analysis.py, not directly.')
