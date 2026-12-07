#!/usr/bin/env python3
r"""Experiment 2, model-consistent 3D hand-position residual cutoff analysis.

This is an INDEPENDENT diagnostic, not a replacement for kinematic preprocessing.

Original MOT (unfiltered) -> interpolate to the same uniform time grid as the
verified Experiment 2 code -> correct translations/rotations -> OpenSim hand_r
origin 3D position. Repeat after filtering MOT COORDINATES with second-order
zero-phase Butterworth at each cutoff. RMS Euclidean 3D position difference
(raw-vs-filtered) is calculated on the reference-10-Hz forward reach window.

The exact archived sample is loaded from a local source manifest; original trial IDs are preserved.
Subject/condition-balanced random sampling is deterministic (seed), traceable,
and independent of outcome significance. The high-cutoff linear regression
intercept heuristic is a *diagnostic*, NOT an infallible optimality test.

Usage: see the README for the fixed-roster command.

Requires Python with pandas numpy scipy matplotlib opensim installed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt

# Reuse EXACT unit conversion, MOT header reading and filtering code.
import preprocess_opensim_batched_full as core
from source_manifest import REPO, load_sources, check_output

HERE = Path(__file__).resolve().parent
SELECTION = REPO / "Data/1_Residual_Filter_Selection/Experiment_3/selected_trials.csv"
RMS_COL = 'Residual_3D_RMS_m'
PROFILE_COLUMNS = ['Subject','Condition','Trial','Selected_MOT','OpenSim_model',
                   'Cutoff_Hz',RMS_COL,'N_forward_samples','Forward_onset_s',
                   'Forward_peak_s','Forward_offset_s','Status','Reason']


def parse_cutoffs(s):
    values = tuple(float(x.strip()) for x in s.split(',') if x.strip())
    if len(values) < 5 or len(set(values)) != len(values) or not all(0 < x < 30 for x in values):
        raise ValueError('Supply >=5 distinct positive cutoff frequencies below 30 Hz; actual sample-rate validated per MOT')
    if tuple(sorted(values)) != values:
        raise ValueError('Cutoffs must be strictly ascending')
    if 10.0 not in values:
        raise ValueError('Reference segmentation needs 10.0 in cutoff list')
    return values


def configs(args, cutoffs):
    return {'version':'exp2_residual_model_consistent_fixed_roster_v1',
            'seed':args.seed,'trials_per_cell':args.trials_per_cell,'selection':'fixed archived trial roster',
            'cutoffs_hz':list(cutoffs),'regression_tail_min_hz':args.tail_min_hz,
            'reference_cutoff_hz':10.0,
            'rms_scope':'forward_only_10pct_reference_3D_hand_speed',
            'raw': 'unfiltered MOT coordinates interpolated to uniform time grid',
            'filtered':'2nd order Butterworth filtfilt applied to MOT coordinates',
            'station':'hand_r body origin (0,0,0) in ground',
            'metric':'root-mean-square of Euclidean raw-minus-filtered XYZ position displacement',
            'baseline_sampling': 'fixed archived selection, one trial from each baseline block',
            'artifact': 'regression-extrapolation diagnostic; do not equate with ground-truth optimal filter'}


def guard_output(out, cfg, sample, confirm_only=False):
    out.mkdir(parents=True,exist_ok=True)
    config_file=out/'00_Analysis_settings.json'
    sample_file=out/'00_Stratified_selected_trials.csv'
    if config_file.exists():
        old=json.loads(config_file.read_text(encoding='utf-8'))
        if old!=cfg:
            raise RuntimeError(f'Existing results use different settings: {out}. Use a NEW --out path.')
        existing=pd.read_csv(sample_file)
        if not existing[['Subject','Condition','Trial','Selected_MOT']].equals(sample[['Subject','Condition','Trial','Selected_MOT']]):
            raise RuntimeError('Saved trial sample differs from current manifest. Use a NEW --out path.')
    elif not confirm_only:
        config_file.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
        sample.to_csv(sample_file,index=False)
    return sample_file


def raw_motion(osim, mot, model):
    table=osim.TimeSeriesTable(str(mot))
    raw_t=np.asarray(list(table.getIndependentColumn()),dtype=float)
    labels=list(table.getColumnLabels())
    matrix=np.column_stack([[float(table.getDependentColumn(name)[i])
                    for i in range(table.getDependentColumn(name).size())] for name in labels])
    if matrix.shape[0]<30 or not np.isfinite(matrix).all():
        raise RuntimeError(f'Not enough finite MOT samples: {mot}')
    if np.any(np.diff(raw_t)<=0):
        raise RuntimeError(f'Non-monotonic times in {mot}')
    # EXACT reference interpolation method (core.filter_uniform uses this).
    dt=float(np.mean(np.diff(raw_t)))
    times=np.arange(raw_t[0],raw_t[-1],dt)
    fs=1/dt
    mat_uniform=interp1d(raw_t,matrix,axis=0,kind='linear',fill_value='extrapolate')(times)
    degrees=core.motion_file_in_degrees(mot)
    coord_set=model.getCoordinateSet()
    selected=[(coord_set.get(name),j) for j,name in enumerate(labels) if coord_set.contains(name)]
    present={c.getName() for c,_ in selected}
    missing=set(core.JOINT_NAMES.values())-present
    if missing: raise RuntimeError(f'Missing required arm coordinates: {missing}')
    return times, mat_uniform, selected, degrees,fs


def xyz_from_coordinates(osim,model,state,hand,station,selected,matrix,degrees):
    trajectories=[]
    for coord,j in selected:
        trajectories.append(core.coordinate_values(matrix[:,j],int(coord.getMotionType()),
                                                    degrees,'processed_files_corrected'))
    xyz=np.empty((len(matrix),3),dtype=float)
    for i in range(len(matrix)):
        for (coord,_),values in zip(selected,trajectories):
            coord.setValue(state,float(values[i]),False)
        model.assemble(state)
        model.realizePosition(state)
        point=hand.findStationLocationInGround(state,station)
        xyz[i]=[float(point[0]),float(point[1]),float(point[2])]
    if not np.isfinite(xyz).all(): raise RuntimeError('Invalid OpenSim 3D hand position')
    return xyz


def forward_window(times, xyz10, matrix10, selected, degrees):
    # Derive 10%-threshold interval from the SAME 10-Hz-position grid for every
    # cutoff. This is an approximation to official velocity-based segmentation
    # used for window selection ONLY, never as final research outcomes.
    speed=np.linalg.norm(np.gradient(xyz10,times,axis=0),axis=1)
    shoulder_idx=None
    for coord,j in selected:
        if coord.getName()==core.JOINT_NAMES['s_flex']:
            shoulder_idx=j
            break
    if shoulder_idx is None: raise RuntimeError('Missing right shoulder flexion')
    shoulder=core.coordinate_values(matrix10[:,shoulder_idx],1,degrees,'processed_files_corrected')
    shouldermax=int(np.argmax(shoulder))
    eligible=np.flatnonzero((times>=0.5) & (np.arange(len(times))<=shouldermax))
    if len(eligible)<4: raise RuntimeError('No eligible forward speed peak before shoulder maximum')
    peak=int(eligible[np.argmax(speed[eligible])])
    cutoff=.1*float(speed[peak])
    before=np.flatnonzero(speed[:peak]<cutoff)
    after=np.flatnonzero(speed[peak+1:]<cutoff)
    if len(before)==0 or len(after)==0: raise RuntimeError('10% threshold crossing missing')
    onset=int(before[-1]+1)
    offset=int(peak+1+after[0])
    duration=float(times[offset]-times[onset])
    if offset-onset<8 or duration<0.14 or duration>3.0:
        raise RuntimeError(f'Unexpected forward window: {duration:.3f}s; check QC')
    return onset,peak,offset


def trial_worker(args):
    # Load OpenSim once per subject/session worker for speed.
    rows,cutoffs,outstr=args
    import opensim as osim
    result=[]
    model=None;model_file=None
    out=Path(outstr)
    for row in rows:
        mot=Path(row['Selected_MOT'])
        profile=out/'Trial_profiles'/f"{row['Subject']}_{re.sub('[^a-zA-Z0-9_-]','_',row['Condition'])}_trial{int(row['Trial']):03d}.csv"
        try:
            if profile.exists():
                try:
                    old=pd.read_csv(profile)
                    if len(old)==len(cutoffs) and np.allclose(old.Cutoff_Hz.to_numpy(),cutoffs) and set(old.Status)=={'OK'}:
                        print(f'[SKIP] {row["Subject"]} | {row["Condition"]} | trial {row["Trial"]}',flush=True)
                        result.append((row['Subject'],row['Condition'],row['Trial'],'SKIPPED',''))
                        continue
                except Exception: pass
                raise RuntimeError(f'Existing trial profile is invalid, preserved for review: {profile}')
            model_path=Path(row['OpenSim_model'])
            if not mot.is_file() or not model_path.is_file():
                raise FileNotFoundError(f'Missing raw file/model: {mot}; {model_path}')
            if model is None or model_file!=model_path:
                model=osim.Model(str(model_path))
                model_file=model_path
            times,uniform,selected,degrees,fs=raw_motion(osim,mot,model)
            if max(cutoffs)>=fs/2:
                raise RuntimeError(f'Cutoff >= Nyquist; Fs={fs:.2f} Hz')
            state=model.initSystem()
            for coord,_ in selected: coord.setLocked(state,False)
            hand=model.getBodySet().get('hand_r')
            station=osim.Vec3(0,0,0)
            xyz_raw=xyz_from_coordinates(osim,model,state,hand,station,selected,uniform,degrees)
            xyz_filtered={}
            mat10=None
            for fc in cutoffs:
                b,a=butter(2,fc/(fs/2),btype='low')
                matrix_f=filtfilt(b,a,uniform,axis=0)
                xyz_filtered[fc]=xyz_from_coordinates(osim,model,state,hand,station,selected,matrix_f,degrees)
                if abs(fc-10.0)<1e-7:mat10=matrix_f
            # 10Hz window only; common across cutoff frequencies.
            onset,peak,offset=forward_window(times,xyz_filtered[10.0],mat10,selected,degrees)
            use=slice(onset,offset+1)
            profile_rows=[]
            for fc in cutoffs:
                diff=xyz_raw[use]-xyz_filtered[fc][use]
                rms=float(np.sqrt(np.mean(np.sum(diff**2,axis=1))))
                profile_rows.append(dict(Subject=row['Subject'],Condition=row['Condition'],
                    Trial=int(row['Trial']),Selected_MOT=str(mot),OpenSim_model=str(model_path),
                    Cutoff_Hz=fc,Residual_3D_RMS_m=rms,N_forward_samples=offset-onset+1,
                    Forward_onset_s=float(times[onset]),Forward_peak_s=float(times[peak]),
                    Forward_offset_s=float(times[offset]),Status='OK',Reason=''))
            profile.parent.mkdir(parents=True,exist_ok=True)
            tmp=profile.with_suffix('.partial')
            pd.DataFrame(profile_rows,columns=PROFILE_COLUMNS).to_csv(tmp,index=False)
            os.replace(tmp,profile)
            qc=pd.DataFrame({'time_s':times,
               'speed_from_10Hz_position_m_s':np.linalg.norm(np.gradient(xyz_filtered[10.0],times,axis=0),axis=1),
               'in_forward_window':[(onset<=i<=offset) for i in range(len(times))],
               'raw_hand_x_m':xyz_raw[:,0],
               'raw_hand_y_m':xyz_raw[:,1],
               'raw_hand_z_m':xyz_raw[:,2],
               'filtered10_hand_x_m':xyz_filtered[10.0][:,0],
               'filtered10_hand_y_m':xyz_filtered[10.0][:,1],
               'filtered10_hand_z_m':xyz_filtered[10.0][:,2]})
            qcdir=out/'QC_traces';qcdir.mkdir(parents=True,exist_ok=True)
            qc.to_csv(qcdir/profile.name,index=False)
            print(f'[OK] {row["Subject"]} | {row["Condition"]} | Trial {row["Trial"]} | {mot.name} | forward {times[onset]:.2f}-{times[offset]:.2f}s',flush=True)
            result.append((row['Subject'],row['Condition'],row['Trial'],'OK',''))
        except Exception as ex:
            msg=f'{type(ex).__name__}: {ex}'
            print(f'[FAILED] {mot} | {msg}',flush=True)
            result.append((row['Subject'],row['Condition'],row['Trial'],'FAILED',msg))
            model=None;model_file=None
    return result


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


def summarize(out,cutoffs,tail_min):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    profiles=sorted((out/'Trial_profiles').glob('*.csv'))
    valid=[]
    for p in profiles:
        a=pd.read_csv(p)
        if len(a)==len(cutoffs) and np.allclose(a.Cutoff_Hz,cutoffs):valid.append(a)
    if not valid:
        print('[INFO] No complete trial profiles available for summary.');return
    trials=pd.concat(valid,ignore_index=True)
    trials.to_csv(out/'01_Trial_Residuals.csv',index=False)
    subject_cond=trials.groupby(['Subject','Condition','Cutoff_Hz'],as_index=False)[RMS_COL].median()
    subject_cond.to_csv(out/'02_Subject_condition_median_residuals.csv',index=False)
    # Each unique subject contributes equally regardless of conditions or trial count.
    subject=subject_cond.groupby(['Subject','Cutoff_Hz'],as_index=False)[RMS_COL].median()
    subject.to_csv(out/'03_Subject_median_residuals.csv',index=False)
    fits=[]
    for sub,g in subject.groupby('Subject'):
        g=g.sort_values('Cutoff_Hz')
        fit=estimate_cutoff(g.Cutoff_Hz,g[RMS_COL],tail_min)
        fits.append({'Subject':sub,'N_conditions':int(subject_cond[subject_cond.Subject==sub].Condition.nunique()),
                    'N_trials':int(trials[trials.Subject==sub][['Condition','Trial']].drop_duplicates().shape[0]),**fit})
    fit_df=pd.DataFrame(fits)
    fit_df.to_csv(out/'04_Per_subject_cutoff_diagnostics.csv',index=False)
    # Across subjects: median and quartiles at each cutoff.
    group=subject.groupby('Cutoff_Hz')[RMS_COL].agg(['median',lambda x:x.quantile(.25),lambda x:x.quantile(.75),'count']).reset_index()
    group.columns=['Cutoff_Hz','Median_RMS_m','Q1_RMS_m','Q3_RMS_m','N_subjects']
    group.to_csv(out/'05_Group_residual_curve.csv',index=False)
    aggregate_fit=estimate_cutoff(group.Cutoff_Hz,group.Median_RMS_m,tail_min)
    ok=fit_df.loc[fit_df.Flag=='OK','Estimated_cutoff_Hz'].dropna().to_numpy()
    # Subject cutoffs are the sampling units; do not pool all trials as independent.
    group_summary={'Total_valid_trials':int(trials[['Subject','Condition','Trial']].drop_duplicates().shape[0]),
                   'Unique_subjects':int(trials.Subject.nunique()),
                   'Subject_condition_cells':int(trials[['Subject','Condition']].drop_duplicates().shape[0]),
                   'Usable_subject_cutoff_fits':int(len(ok)),
                   'Median_subject_cutoff_Hz':float(np.median(ok)) if len(ok) else None,
                   'Subject_cutoff_IQR_Hz':[float(np.quantile(ok,.25)),float(np.quantile(ok,.75))] if len(ok) else None,
                   'Group_median_curve_regression':aggregate_fit,
                   'IMPORTANT':'Residual transition is not ground truth. Review speed/acceleration/jerk and actual kinematic trajectories before finalizing.'}
    (out/'06_Summary_READ_ME.json').write_text(json.dumps(group_summary,indent=2)+'\n',encoding='utf-8')
    fig,ax=plt.subplots(figsize=(10,6))
    for sub,g in subject.groupby('Subject'):
        ax.plot(g.Cutoff_Hz,1000*g[RMS_COL],alpha=.32,lw=1.1)
    ax.plot(group.Cutoff_Hz,1000*group.Median_RMS_m,lw=3,color='#0c6675',label='Median across subjects')
    ax.fill_between(group.Cutoff_Hz,1000*group.Q1_RMS_m,1000*group.Q3_RMS_m,
                    color='#0c6675',alpha=.15,label='Subject IQR')
    if aggregate_fit['Flag']=='OK':
        f0=aggregate_fit['Estimated_cutoff_Hz']
        ax.axvline(f0,ls='--',color='#af5012',lw=1.8,label=f'Regression transition {f0:.1f} Hz')
    ax.set(xlabel='2nd-order zero-phase Butterworth cutoff (Hz)',
           ylabel='3D hand-position residual RMS (mm)',
           title=f'Experiment 3 residual analysis — forward reach only\n{len(subject.Subject.unique())} subjects, {group_summary["Total_valid_trials"]} recordings')
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out/'07_Residual_curve_all_subjects.png',dpi=210)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    colors={'Baseline':'#6d7281','Biceps':'#006e78','Triceps':'#bf6418'}
    for muscle in ['Baseline','Biceps','Triceps']:
        k=subject_cond[subject_cond.Condition.str.startswith(muscle)]
        med=k.groupby(['Subject','Cutoff_Hz'])[RMS_COL].median().reset_index()
        byfreq=med.groupby('Cutoff_Hz')[RMS_COL].median().reset_index()
        ax.plot(byfreq.Cutoff_Hz,byfreq[RMS_COL]*1000,marker='o',markersize=3,
                color=colors[muscle],lw=2,label=f'{muscle}: subject median')
    ax.set(xlabel='Cutoff (Hz)',ylabel='3D hand-position residual RMS (mm)',
           title='Baseline, biceps and triceps — subject-balanced residuals')
    ax.grid(alpha=.2);ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out/'08_Residual_curves_by_condition_type.png',dpi=210)
    plt.close(fig)
    # Sample segmentation QC lets readers catch an accidentally selected return/hold.
    qcfiles=sorted((out/'QC_traces').glob('*.csv'))[:12]
    if qcfiles:
        nplots=len(qcfiles)
        fig,axes=plt.subplots(nplots,1,figsize=(11,max(3*nplots,4)),squeeze=False)
        for ax_arr,qcfile in zip(axes,qcfiles):
            ax=ax_arr[0]; d=pd.read_csv(qcfile)
            ax.plot(d.time_s,d.speed_from_10Hz_position_m_s,lw=1.3,color='#0c6675')
            roi=d[d.in_forward_window.astype(bool)]
            if len(roi):ax.axvspan(roi.time_s.iloc[0],roi.time_s.iloc[-1],alpha=.15,color='#e6a137')
            ax.set(title=qcfile.stem,ylabel='Speed m/s')
            ax.grid(alpha=.15)
        axes[-1][0].set_xlabel('Time (s)')
        fig.suptitle('Segmentation QC — inspect forward-reach window (shaded)',y=.997)
        fig.tight_layout()
        fig.savefig(out/'09_QC_forward_reach_windows_first12.png',dpi=140)
        plt.close(fig)
    print(f'\n[RESULTS] {out}\n{json.dumps(group_summary,indent=2)}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest',type=Path,required=True,help='Local CSV of exact selected MOT/model paths (do not publish)')
    p.add_argument('--out',type=Path,required=True,help='Private output folder outside the repository')
    p.set_defaults(trials_per_cell=2, seed=20261010)
    p.add_argument('--cutoffs',default='2,3,4,5,6,7,8,9,10,11,12,13,14,15')
    p.add_argument('--tail-min-hz',type=float,default=10.)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--limit',type=int,default=0,help='Only process the first N selected trials; 0=all; resumes later')
    p.add_argument('--preflight',action='store_true',help='Check source paths and sampled trial counts without OpenSim')
    p.add_argument('--summary-only',action='store_true',help='Regenerate summaries/figures from existing profile CSVs')
    a=p.parse_args()
    if a.trials_per_cell<1 or a.trials_per_cell>10:p.error('trials-per-cell must be 1..10')
    if a.workers not in [1,2,3,4]:p.error('workers must be 1–4')
    if a.limit<0:p.error('--limit must be 0 or positive')
    cutoffs=parse_cutoffs(a.cutoffs)
    sample=load_sources(a.manifest, SELECTION, 90, 9)
    a.out=check_output(a.out, sample)

    cfg=configs(a,cutoffs)
    print(f'[SELECTION] {len(sample)} selected trials, {sample.Subject.nunique()} subjects, '+
          f"{sample[['Subject','Condition']].drop_duplicates().shape[0]} participant-condition cells",flush=True)
    missing=sample[~sample.apply(lambda r:Path(r.Selected_MOT).is_file() and Path(r.OpenSim_model).is_file(),axis=1)]
    if a.preflight:
        for row in missing.head(15).itertuples():
            print(f'[MISSING] {row.Subject} {row.Condition} Trial {row.Trial}: {row.Selected_MOT} or model',flush=True)
        print(f'[PREFLIGHT] {len(sample)-len(missing)} paths complete, {len(missing)} missing; no processing performed',flush=True)
        return
    if len(missing):
        raise SystemExit(f'[STOP] {len(missing)} trial/model pairs missing. Fix source paths before running; use --preflight.')
    guard_output(a.out,cfg,sample)
    if not a.summary_only:
        subset=sample.iloc[:a.limit] if a.limit else sample
        chunks=[g.to_dict('records') for _,g in subset.groupby('OpenSim_model',sort=True)]
        log=[]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(trial_worker,(rows,cutoffs,str(a.out))) for rows in chunks]
            for fut in as_completed(futures):
                log.extend(fut.result())
        pd.DataFrame(log,columns=['Subject','Condition','Trial','Status','Error']).to_csv(
            a.out/'00_Processing_status_latest_run.csv',index=False)
        fail=sum(status=='FAILED' for _,_,_,status,_ in log)
        print(f'[RUN COMPLETE] {len(log)} recordings requested, {fail} failures',flush=True)
    summarize(a.out,cutoffs,a.tail_min_hz)

if __name__=='__main__':main()
