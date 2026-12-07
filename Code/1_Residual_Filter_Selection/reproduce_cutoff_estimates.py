"""Reproduce residual cutoff estimates from the supplied derived trial residuals.
This script does not regenerate residuals from raw OpenSim recordings.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

def estimate_cutoff(freq,rms,tail_min):
    """Linear high-frequency-tail extrapolation to f=0; find first crossing.

    Regression is computed on the high-frequency, more-nearly-linear residual
    tail; its intercept estimates the irreducible noise residual. Frequencies
    where rms(fc) <= intercept identify a transition. No intersection or poor
    data return NA, rather than inventing a cutoff.
    """
    f=np.asarray(freq,dtype=float);r=np.asarray(rms,dtype=float)
    if not np.isfinite(r).all() or np.any(r<0) or len(f)<5:
        return {'Estimated_cutoff_Hz':np.nan,'Tail_intercept_m':np.nan,
                'Tail_slope_m_per_Hz':np.nan,'Tail_r_squared':np.nan,'Flag':'invalid_input'}
    tail=f>=tail_min
    if tail.sum()<4:
        return {'Estimated_cutoff_Hz':np.nan,'Tail_intercept_m':np.nan,
                'Tail_slope_m_per_Hz':np.nan,'Tail_r_squared':np.nan,'Flag':'too_few_high_freq_points'}
    slope,intercept=np.polyfit(f[tail],r[tail],deg=1)
    predicted=intercept+slope*f[tail]
    ss_res=np.sum((r[tail]-predicted)**2)
    ss_tot=np.sum((r[tail]-np.mean(r[tail]))**2)
    r2=float(1-ss_res/ss_tot) if ss_tot>1e-15 else np.nan
    flag='OK'
    if not(np.isfinite(intercept) and np.isfinite(slope)) or intercept<=0 or slope>=0:
        flag='invalid_high_freq_fit'
    crosses=np.where(r<=intercept)[0]
    if flag=='OK' and len(crosses):
        j=int(crosses[0])
        if j==0:
            flag='below_tested_cutoff_range'
            result=np.nan
        else:
            x1,x2=f[j-1],f[j]
            y1,y2=r[j-1],r[j]
            result=float(x1+(intercept-y1)*(x2-x1)/(y2-y1)) if y1!=y2 else float(x2)
    elif flag=='OK':
        flag='above_tested_cutoff_range'
        result=np.nan
    else: result=np.nan
    if flag=='OK' and (not np.isfinite(r2) or r2<0.90):
        flag='weak_high_freq_linearity'
        result=np.nan
    return {'Estimated_cutoff_Hz':result,'Tail_intercept_m':float(intercept),
            'Tail_slope_m_per_Hz':float(slope),'Tail_r_squared':r2,'Flag':flag}

GROUPS = {'Experiments_1_and_2': (126, 13, 63), 'Experiment_3': (90, 9, 45)}
RMS = 'Residual_3D_RMS_m'
KEYS = ['Subject', 'Condition', 'Trial']
FREQ = list(range(2, 16))

def reproduce(folder, out, expected):
    d = pd.read_csv(folder / 'trial_residuals.csv')
    selected = pd.read_csv(folder / 'selected_trials.csv')
    cfg = json.loads((folder / 'analysis_settings.json').read_text())
    if d.isna().any().any() or d.duplicated(KEYS + ['Cutoff_Hz']).any():
        raise ValueError('Missing or duplicate residual records')
    if selected.duplicated(KEYS).any() or set(map(tuple, selected[KEYS].values)) != set(map(tuple, d[KEYS].values)):
        raise ValueError('Selected trial roster mismatch')
    if not np.isfinite(d[RMS]).all() or (d[RMS] < 0).any():
        raise ValueError('Invalid RMS residuals')
    if not all(sorted(g.Cutoff_Hz.tolist()) == FREQ for _, g in d.groupby(KEYS)):
        raise ValueError('Unexpected frequency grid')
    if (len(selected), d.Subject.nunique(), len(d[['Subject','Condition']].drop_duplicates())) != expected:
        raise ValueError('Unexpected cohort or trial count')
    tail = float(cfg['regression_tail_min_hz'])
    sc = d.groupby(['Subject','Condition','Cutoff_Hz'],as_index=False)[RMS].median()
    sub = sc.groupby(['Subject','Cutoff_Hz'],as_index=False)[RMS].median()
    group = sub.groupby('Cutoff_Hz')[RMS].agg(['median',lambda x:x.quantile(.25),lambda x:x.quantile(.75),'count']).reset_index()
    group.columns = ['Cutoff_Hz','Median_RMS_m','Q1_RMS_m','Q3_RMS_m','N_subjects']
    fits=[]
    for subject,g in sub.groupby('Subject'):
        g=g.sort_values('Cutoff_Hz')
        fits.append({'Subject':subject,'N_conditions':int(sc[sc.Subject==subject].Condition.nunique()),'N_trials':int(d[d.Subject==subject][['Condition','Trial']].drop_duplicates().shape[0]),**estimate_cutoff(g.Cutoff_Hz,g[RMS],tail)})
    fit_df=pd.DataFrame(fits)
    ok=fit_df.loc[fit_df.Flag=='OK','Estimated_cutoff_Hz'].dropna().to_numpy()
    fit=estimate_cutoff(group.Cutoff_Hz,group.Median_RMS_m,tail)
    summary={'Total_valid_trials':len(selected),'Unique_subjects':d.Subject.nunique(),'Subject_condition_cells':len(d[['Subject','Condition']].drop_duplicates()),'Usable_subject_cutoff_fits':len(ok),'Median_subject_cutoff_Hz':float(np.median(ok)) if len(ok) else None,'Subject_cutoff_IQR_Hz':[float(np.quantile(ok,.25)),float(np.quantile(ok,.75))] if len(ok) else None,'Group_median_curve_regression':fit}
    # pandas can return NumPy scalar counts; convert to ordinary Python ints.
    summary={k:int(v) if isinstance(v,np.integer) else v for k,v in summary.items()}
    out.mkdir(parents=True,exist_ok=True)
    for name,frame in [('02_Subject_condition_median_residuals',sc),('03_Subject_median_residuals',sub),('04_Per_subject_cutoff_diagnostics',fit_df),('05_Group_residual_curve',group)]:
        frame.to_csv(out/(name+'.csv'),index=False)
    (out/'06_Summary_READ_ME.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(f'{folder.name}: {fit["Estimated_cutoff_Hz"]:.12f} Hz; {len(selected)} trials; {d.Subject.nunique()} participants')

def main():
    repo=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=repo/'Data'/'1_Residual_Filter_Selection')
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'generated_results')
    args=p.parse_args()
    for group,expected in GROUPS.items():
        reproduce(args.data_dir/group,args.out/group,expected)

if __name__=='__main__':
    main()
