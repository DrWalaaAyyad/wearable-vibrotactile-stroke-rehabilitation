#!/usr/bin/env python3
"""Extract the 15 manuscript outcomes from one processed 6-Hz kinematic CSV.
Uses the original reviewed metric formulas and sample-window rules. Does not
perform automatic boundary selection, raw OpenSim preprocessing, source matching,
order assignment, or statistical modeling. Input boundaries must already be chosen.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def read_kinematics(p:Path):
    d=pd.read_csv(p,low_memory=False)
    d.columns=d.columns.str.strip()
    required={'time','hand_speed_m_s','s_flex','e_flex'}
    if not required.issubset(d.columns):
        raise ValueError(f'Missing required kinematics: {sorted(required-set(d.columns))}')
    d=d.copy()
    for k in required:d[k]=pd.to_numeric(d[k],errors='coerce')
    d=d.dropna(subset=list(required)).sort_values('time').drop_duplicates('time')
    if len(d)<6:raise ValueError('Insufficient valid kinematic samples')
    if (np.diff(d.time.to_numpy(float))<=0).any():raise ValueError('Nonincreasing time stamps')
    return d


def compute_metrics(d, onset, offset):
    if onset < d.time.iloc[0]-0.002 or offset > d.time.iloc[-1]+0.002:
        raise ValueError('Segmentation window outside kinematic data')
    seg=d.loc[d.time.between(onset-0.00051,offset+0.00051)].copy()
    if len(seg)<6:raise ValueError('Fewer than 6 samples inside reach interval')
    t=seg.time.to_numpy(float)
    s=seg.hand_speed_m_s.to_numpy(float)
    if not np.all(np.isfinite(s)) or np.min(s)<-1e-4:
        raise ValueError('Invalid magnitude of speed')
    a=np.gradient(s,t,edge_order=1)
    j=np.gradient(a,t,edge_order=1)
    peak=int(np.argmax(s));peak_t=float(t[peak])
    if peak==0 or peak>=len(t)-1:
        raise ValueError('Peak at segmented boundary; phases cannot be estimated')
    p=slice(None,peak+1);q=slice(peak,None)
    m=lambda v: float(np.mean(v))
    out={
       'total_duration':float(offset-onset),'mean_speed':m(s),
       'mean_accel_start_end':m(a),'mean_jerk_start_end':m(j),
       'peak_speed':float(s[peak]),'peak_timing':float(peak_t-onset),
       'mean_speed_start_peak':m(s[p]),'mean_accel_start_peak':m(a[p]),
       'mean_jerk_start_peak':m(j[p]),'peak_acceleration':float(np.max(a[p])),
       'peak_end_duration':float(offset-peak_t),'mean_speed_peak_end':m(s[q]),
       'mean_accel_peak_end':m(a[q]),'mean_jerk_peak_end':m(j[q]),
       'min_acceleration':float(np.min(a[q])),
    }
    if not all(np.isfinite(v) for v in out.values()):raise ValueError('Non-finite metric')
    out['_samples_in_reach']=len(seg)
    out['_actual_first_sample_s']=float(t[0]);out['_actual_last_sample_s']=float(t[-1]);out['_peak_time_absolute_s']=peak_t
    return out



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--onset',type=float,required=True)
    p.add_argument('--offset',type=float,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if not np.isfinite([args.onset,args.offset]).all() or args.offset<=args.onset:
        p.error('Require finite, increasing onset and offset')
    if args.output.exists():
        raise FileExistsError(args.output)
    results=compute_metrics(read_kinematics(args.input),args.onset,args.offset)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([results]).to_csv(args.output,index=False)

if __name__=='__main__':
    main()
