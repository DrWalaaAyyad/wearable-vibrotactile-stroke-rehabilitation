#!/usr/bin/env python3
"""Shared, order-adjusted LMM core for both ForwardReach experiments.

Statistical specification and contrast construction retain the user's reviewed
analysis_core.py methodology (random-intercept MixedLM; within-condition outcome
standardization for fitting; REML; sequential lbfgs/powell/cg convergence
fallbacks; normal-approximation planned-contrast CIs and P values).

This independent module avoids altering the original analysis_core.py and makes
the reviewed-metrics reanalysis package self-contained. Results are compared
against the original review-run tables by run_unified_full_analysis.py.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from patsy import build_design_matrices
from statsmodels.formula.api import mixedlm

VERSION='Unified_ForwardReach_Statistics_compatible_v3'
E1 = ['Biceps 250 ms','Biceps 330 ms','Biceps 480 ms',
      'Triceps 100 ms','Triceps 250 ms','Triceps 330 ms','Triceps 480 ms']
E2 = ['Baseline','Biceps 100 ms','Biceps 330 ms','Triceps 100 ms','Triceps 330 ms']
BICEPS_9={'subject1','subject2','subject3','subject4','subject5','subject6','subject7','subject8','subject9'}
TRICEPS_9={'subject1','subject2','subject3','subject4','subject5','subject10','subject11','subject12','subject13'}
SHARED_5=BICEPS_9 & TRICEPS_9
METRICS=[
 ('Overall','Total Duration','s','total_duration'),
 ('Overall','Mean Speed','m/s','mean_speed'),
 ('Overall','Mean Tangential Acceleration, Entire Reach','m/s²','mean_accel_start_end'),
 ('Overall','Mean Speed-Derived Jerk, Entire Reach','m/s³','mean_jerk_start_end'),
 ('Acceleration Phase','Peak Speed','m/s','peak_speed'),
 ('Acceleration Phase','Time to Peak Speed','s','peak_timing'),
 ('Acceleration Phase','Mean Speed, Onset-to-Peak','m/s','mean_speed_start_peak'),
 ('Acceleration Phase','Mean Tangential Acceleration, Onset-to-Peak','m/s²','mean_accel_start_peak'),
 ('Acceleration Phase','Mean Speed-Derived Jerk, Onset-to-Peak','m/s³','mean_jerk_start_peak'),
 ('Acceleration Phase','Peak Tangential Acceleration','m/s²','peak_acceleration'),
 ('Deceleration Phase','Peak-to-Offset Duration','s','peak_end_duration'),
 ('Deceleration Phase','Mean Speed, Peak-to-Offset','m/s','mean_speed_peak_end'),
 ('Deceleration Phase','Mean Tangential Acceleration, Peak-to-Offset','m/s²','mean_accel_peak_end'),
 ('Deceleration Phase','Mean Speed-Derived Jerk, Peak-to-Offset','m/s³','mean_jerk_peak_end'),
 ('Deceleration Phase','Minimum Tangential Acceleration','m/s²','min_acceleration'),
]
INFO={key:{'phase':p,'label':name,'unit':unit} for p,name,unit,key in METRICS}


def exp1_families():
    return [
        {'group':'Exp1_Biceps_9','conditions':E1[:3],'subjects':BICEPS_9,
         'pairs':[('Biceps 250 ms','Biceps 330 ms'),
                  ('Biceps 250 ms','Biceps 480 ms'),('Biceps 330 ms','Biceps 480 ms')],
         'loso':True},
        {'group':'Exp1_Triceps_9','conditions':E1[3:],'subjects':TRICEPS_9,
         'pairs':[(E1[i],E1[j]) for i in range(3,7) for j in range(i+1,7)],
         'loso':True},
        {'group':'Exp1_MatchedMuscle_5',
         'conditions':[E1[0],E1[4],E1[1],E1[5],E1[2],E1[6]],
         'subjects':SHARED_5,
         'pairs':[(f'Triceps {v} ms',f'Biceps {v} ms') for v in (250,330,480)],
         'loso':True},
    ]


def exp2_families():
    return [
        {'group':'Exp2_All_9','conditions':E2,'subjects':None,
         'pairs':[(c,'Baseline') for c in E2[1:]] +
                 [('Biceps 100 ms','Biceps 330 ms'),
                  ('Triceps 100 ms','Triceps 330 ms'),
                  ('Triceps 100 ms','Biceps 100 ms'),
                  ('Triceps 330 ms','Biceps 330 ms')],
         'loso':True}
    ]


def group_data(df,group):
    d=df.loc[df.Condition.isin(group['conditions'])].copy()
    if group['subjects'] is not None:
        d=d.loc[d.Subject.isin(group['subjects'])]
    d['Condition']=pd.Categorical(d.Condition,categories=group['conditions'],ordered=False)
    counts=d.groupby(['Subject','Condition'],observed=True).size().unstack(fill_value=0)
    counts=counts.reindex(columns=group['conditions'],fill_value=0)
    if set(d.Condition.astype(str)) != set(group['conditions']) or (counts == 0).any().any():
        raise ValueError(f"{group['group']}: incomplete participant-condition coverage")
    expected_n=len(group['subjects']) if group['subjects'] is not None else 9
    if d.Subject.nunique()!=expected_n:
        raise ValueError(f"{group['group']}: expected {expected_n} subjects, got {d.Subject.nunique()}")
    return d


def mixed_model(df, metric, conditions, order_adjusted=False):
    columns=['Subject','Condition',metric] + (['OrderZ'] if order_adjusted else [])
    data=df[columns].dropna().copy().rename(columns={metric:'Yraw'})
    data['Condition']=pd.Categorical(data.Condition,categories=conditions)
    if data.Subject.nunique()<3:
        raise ValueError('Need at least three participants for model')
    if len(data)<12:
        raise ValueError('Too few observations for model')
    mu=float(data.Yraw.mean());scale=float(data.Yraw.std(ddof=0))
    if scale <= 1e-12:
        raise ValueError('Outcome variance too small')
    data['Y']=(data.Yraw-mu)/scale
    formula='Y ~ C(Condition)' + (' + OrderZ' if order_adjusted else '')
    model=mixedlm(formula,data,groups=data.Subject,re_formula='1')
    best=None; errors=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for meth in ('lbfgs','powell','cg'):
            try:
                fitted=model.fit(reml=True,method=meth,disp=False,maxiter=450)
                if fitted.converged:
                    best=fitted
                    break
                errors.append(f'{meth}:not_converged')
            except Exception as e:
                errors.append(f'{meth}:{str(e)[:85]}')
    if best is None:
        raise RuntimeError('Mixed model did not converge: '+ '; '.join(errors))
    fe=best.fe_params
    cov=best.cov_params().loc[fe.index,fe.index].to_numpy(float)
    design_info=best.model.data.design_info
    def model_design(label):
        x={'Condition':pd.Categorical([label],categories=conditions)}
        if order_adjusted:
            x['OrderZ']=[0.0]
        return np.asarray(build_design_matrices([design_info],pd.DataFrame(x))[0],float).reshape(-1)
    design={c:model_design(c) for c in conditions}
    meta={'n_trials':len(data), 'n_subjects':data.Subject.nunique(),
          'converged':bool(best.converged),'order_adjusted':order_adjusted,
          'order_beta':float(fe.get('OrderZ',np.nan))*scale,
          'order_p_raw':float(best.pvalues.get('OrderZ',np.nan)),
          'random_intercept_variance_scaled':float(best.cov_re.iloc[0,0]),
          'residual_variance_scaled':float(best.scale)}
    return best,scale,cov,design,meta


def contrasts_for_group(df,group,metric,adjust_order):
    conditions=group['conditions']
    fit,scale,cov,rows,meta=mixed_model(df,metric,conditions,adjust_order)
    beta=fit.fe_params.to_numpy(float)
    out=[]
    for a,b in group['pairs']:
        contrast=rows[a]-rows[b]
        estimate=float(contrast @ beta)*scale
        se=float(np.sqrt(max(0.0,contrast@cov@contrast)))*scale
        z=estimate/se if se>0 else np.nan
        p=float(2*stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
        out.append({'metric_key':metric,'metric':INFO[metric]['label'],
                    'phase':INFO[metric]['phase'],'unit':INFO[metric]['unit'],
                    'analysis_group':group['group'],'condition_A':a,'condition_B':b,
                    'contrast':f'{a} vs {b}','estimate_A_minus_B':estimate,
                    'SE':se,'z':z,'CI95_low':estimate-1.96*se,
                    'CI95_high':estimate+1.96*se,'p_raw':p,
                    'n_subjects':meta['n_subjects'],'n_trials':meta['n_trials'],
                    'model_order_adjusted':adjust_order})
    return out,meta
