#!/usr/bin/env python3
"""Final Experiment 2 filter-validation: TRUE OpenSim 3D, 6 vs 10 Hz.

Select 27 retained trials: one baseline, one biceps, and one triceps trial
for each of 9 subjects from the strictly audited Exp2 900-MOT inventory.
Uses the confirmed 27-trial source manifest; it must be a subset of the archived 90-trial selection.

Uses exact corrected OpenSim hand_r station VELOCITY calculation from
preprocess_opensim_batched_full.py, second-order zero-phase Butterworth applied
to uniformized original MOT joint coordinates, converting rotation degrees
without touching pelvis translations (meters).  Only cutoff changes.

For comparable metrics, both cutoff trajectories use identical onset, peak,
and offset indices defined by the 10-Hz speed signal, first reach before
maximum shoulder flexion. Independent 6Hz segmentation is QC only.

DOES NOT overwrite main Exp1/Exp2 preprocessing or residual-analysis outputs.

Usage: see the README.
"""
from __future__ import annotations
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import preprocess_opensim_batched_full as core
from source_manifest import REPO, load_sources, check_output

HERE=Path(__file__).resolve().parent
REQUIRED=['Subject','Condition','Trial','Selected_MOT','OpenSim_model']
METRICS=['Peak_speed_m_s','Mean_speed_m_s','Peak_3D_accel_m_s2',
         'Mean_3D_accel_m_s2','Mean_3D_jerk_m_s3','Peak_3D_jerk_m_s3',
         'Postpeak_speed_AUC_m','Deceleration_slope_m_s2','Mean_postpeak_jerk_m_s3',
         'Peak_to_end_duration_s']


def segment(df):
    """10% speed onset+offset: first forward peak before max shoulder flex."""
    t=df.time.to_numpy(dtype=float)
    speed=df.hand_speed_m_s.to_numpy(dtype=float)
    shoulder=df.s_flex.to_numpy(dtype=float)
    if (not np.all(np.isfinite(speed))) or (not np.all(np.isfinite(t))) or np.any(np.diff(t)<=0):
        raise ValueError('Invalid speed/time series')
    shoulder_max=int(np.argmax(shoulder))
    possible=np.flatnonzero((t>=.5) & (np.arange(len(t))<=shoulder_max))
    if len(possible)<3: raise ValueError('No forward speed peak before max shoulder flexion')
    peak=int(possible[np.argmax(speed[possible])])
    threshold=0.1*float(speed[peak])
    before=np.flatnonzero(speed[:peak]<threshold)
    after=np.flatnonzero(speed[peak+1:]<threshold)
    if not len(before) or not len(after):raise ValueError('10% crossings unavailable')
    onset=int(before[-1]+1)
    offset=int(peak+1+after[0])
    duration=float(t[offset]-t[onset])
    if offset-onset<8 or not (.14<=duration<=3.0):
        raise ValueError(f'Unusual segment: {duration:.3f}s; inspect QC')
    return onset,peak,offset


def calc_metrics(data:pd.DataFrame,window):
    start,peak,end=window
    df=data.iloc[start:end+1]
    pos_peak=peak-start
    t=df.time.to_numpy(dtype=float)
    speed=df.hand_speed_m_s.to_numpy(dtype=float)
    accel=df.hand_accel_m_s2.to_numpy(dtype=float)
    jerk=df.hand_jerk_m_s3.to_numpy(dtype=float)
    post_t=t[pos_peak:]
    post_sp=speed[pos_peak:]
    signed_accel=np.gradient(speed,t)
    out={
        'Peak_speed_m_s':float(np.max(speed)),
        'Mean_speed_m_s':float(np.mean(speed)),
        'Peak_3D_accel_m_s2':float(np.max(accel)),
        'Mean_3D_accel_m_s2':float(np.mean(accel)),
        'Mean_3D_jerk_m_s3':float(np.mean(jerk)),
        'Peak_3D_jerk_m_s3':float(np.max(jerk)),
        'Postpeak_speed_AUC_m':float(np.trapezoid(post_sp,post_t) if hasattr(np,'trapezoid') else np.trapz(post_sp,post_t)),
        'Deceleration_slope_m_s2':float(np.polyfit(post_t,post_sp,1)[0]),
        'Mean_postpeak_jerk_m_s3':float(np.mean(jerk[pos_peak:])),
        'Peak_to_end_duration_s':float(t[-1]-t[pos_peak]),
        'Mean_signed_accel_m_s2':float(np.mean(signed_accel)),
    }
    return out


def profile_name(row):
    safe=re.sub(r'[^A-Za-z0-9_-]+','_',str(row['Condition'])).strip('_')
    return f"{row['Subject']}_{safe}_Trial{int(row['Trial']):03d}"


def worker(args):
    rows,outstr=args
    import opensim as osim
    out=Path(outstr)
    results=[]
    model=None
    model_file=None
    for row in rows:
        name=profile_name(row)
        metrics_file=out/'Trial_metrics'/f'{name}.csv'
        curves_file=out/'Trial_curves'/f'{name}.csv'
        if metrics_file.exists() and curves_file.exists():
            try:
                saved=pd.read_csv(metrics_file)
                curves=pd.read_csv(curves_file)
                if (len(saved)==2 and sorted(saved.Cutoff_Hz.tolist())==[6,10]
                    and set(saved.Status)=={'OK'} and len(curves)>20
                    and {'speed_6Hz','speed_10Hz','accel_6Hz','accel_10Hz','jerk_6Hz','jerk_10Hz'}.issubset(curves.columns)):
                    print(f'[SKIP] {name} (validated prior result)',flush=True)
                    results.append((name,'SKIPPED',''))
                    continue
            except Exception:pass
            print(f'[FAILED] {name}: existing result files are invalid; not overwriting',flush=True)
            results.append((name,'FAILED','Previous output invalid; move it aside before rerunning'))
            continue
        mot=Path(row['Selected_MOT']); model_path=Path(row['OpenSim_model'])
        try:
            if not mot.is_file() or not model_path.is_file():
                raise FileNotFoundError(f'Missing {mot} or {model_path}')
            if model is None or model_file!=model_path:
                model=osim.Model(str(model_path))
                model_file=model_path
            degrees=core.motion_file_in_degrees(mot)
            tables={}
            for fc in (6,10):
                data=core.calculate_trial(osim,model,mot,'processed_files_corrected',degrees,cutoff=float(fc))
                tab=pd.DataFrame(data,columns=core.CSV_HEADER)
                if tab.isna().any().any():raise ValueError('Nonfinite output')
                tables[fc]=tab
            a,b=tables[6],tables[10]
            if not np.array_equal(a.time.to_numpy(),b.time.to_numpy()):
                raise ValueError('Different time grids between 6 and 10 Hz')
            first=segment(b)
            try:
                ind6=segment(a)
                independent6_ok=True
            except ValueError as ex:
                # A change in detectability is a QC finding, not a reason to
                # discard perfectly valid, common-window kinematic metrics.
                ind6=None
                independent6_ok=False
                print(f'[QC WARNING] {name}: independent 6Hz segmentation failed: {ex}',flush=True)
            t=b.time.to_numpy(dtype=float)
            onset,peak,offset=first
            rows_summary=[]
            for fc in (6,10):
                m=calc_metrics(tables[fc],first)
                segment_used=ind6 if (fc==6 and independent6_ok) else (first if fc==10 else None)
                rows_summary.append({
                    'Subject':row['Subject'],'Condition':row['Condition'],'Trial':int(row['Trial']),
                    'Selected_MOT':str(mot),'OpenSim_model':str(model_path),
                    'Cutoff_Hz':fc,
                    'Forward_onset_reference10_s':float(t[onset]),
                    'Forward_peak_reference10_s':float(t[peak]),
                    'Forward_offset_reference10_s':float(t[offset]),
                    'Independent_onset_s':float(t[segment_used[0]]) if segment_used else np.nan,
                    'Independent_peak_s':float(t[segment_used[1]]) if segment_used else np.nan,
                    'Independent_offset_s':float(t[segment_used[2]]) if segment_used else np.nan,
                    'Independent_segmentation_OK':bool(segment_used is not None),
                    'N_forward_samples':offset-onset+1,
                    **m,'Status':'OK',
                })
            metrics_file.parent.mkdir(parents=True,exist_ok=True)
            curves_file.parent.mkdir(parents=True,exist_ok=True)
            curves=pd.DataFrame({
                'time_s':t,
                'speed_6Hz':a.hand_speed_m_s,
                'speed_10Hz':b.hand_speed_m_s,
                'accel_6Hz':a.hand_accel_m_s2,
                'accel_10Hz':b.hand_accel_m_s2,
                'jerk_6Hz':a.hand_jerk_m_s3,
                'jerk_10Hz':b.hand_jerk_m_s3,
                'signed_accel_6Hz':np.gradient(a.hand_speed_m_s.to_numpy(),t),
                'signed_accel_10Hz':np.gradient(b.hand_speed_m_s.to_numpy(),t),
                'onset_ref10':np.arange(len(t))==onset,
                'peak_ref10':np.arange(len(t))==peak,
                'offset_ref10':np.arange(len(t))==offset,
                'onset_6':(np.arange(len(t))==ind6[0]) if independent6_ok else np.zeros(len(t),dtype=bool),
                'offset_6':(np.arange(len(t))==ind6[2]) if independent6_ok else np.zeros(len(t),dtype=bool),
                'in_forward_ref10':(np.arange(len(t))>=onset)&(np.arange(len(t))<=offset)
            })
            # Write atomically (resume-safe). Place metrics last, after curves.
            for dest,df in ((curves_file,curves),(metrics_file,pd.DataFrame(rows_summary))):
                tmp=dest.with_name(dest.name+'.partial')
                df.to_csv(tmp,index=False)
                os.replace(tmp,dest)
            if independent6_ok:
                print(f'[OK] {name} | forward {t[onset]:.2f}-{t[offset]:.2f}s | 6Hz offset shift {t[ind6[2]]-t[offset]:+.3f}s',flush=True)
            else:
                print(f'[OK] {name} | forward {t[onset]:.2f}-{t[offset]:.2f}s | independent 6Hz segmentation unavailable',flush=True)
            results.append((name,'OK',''))
        except Exception as ex:
            err=f'{type(ex).__name__}: {ex}'
            print(f'[FAILED] {name} | {err}',flush=True)
            results.append((name,'FAILED',err))
            model=None;model_file=None
    return results


def summaries(out,selection):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    files=sorted((out/'Trial_metrics').glob('*.csv'))
    good=[]
    for f in files:
        a=pd.read_csv(f)
        if len(a)==2 and set(a.Cutoff_Hz)=={6,10} and set(a.Status)=={'OK'}:
            good.append(a)
    if not good:
        print('[INFO] No valid trial data for summaries');return
    data=pd.concat(good,ignore_index=True)
    data.to_csv(out/'01_Trial_6_and_10_Hz_Values.csv',index=False)
    rows=[]
    for key,group in data.groupby(['Subject','Condition','Trial','Selected_MOT'],sort=True):
        df=group.set_index('Cutoff_Hz')
        row=dict(zip(['Subject','Condition','Trial','Selected_MOT'],key))
        for metric in METRICS:
            v6=float(df.loc[6,metric]);v10=float(df.loc[10,metric])
            row[metric+'_6Hz']=v6
            row[metric+'_10Hz']=v10
            row[metric+'_pct_6_vs_10']=100*(v6/v10-1) if abs(v10)>1e-12 else np.nan
        row['Segmentation6_OK']=bool(df.loc[6,'Independent_segmentation_OK'])
        row['Onset_shift_6_minus_10_s']=float(df.loc[6,'Independent_onset_s']-df.loc[10,'Independent_onset_s'])
        row['Peak_shift_6_minus_10_s']=float(df.loc[6,'Independent_peak_s']-df.loc[10,'Independent_peak_s'])
        row['Offset_shift_6_minus_10_s']=float(df.loc[6,'Independent_offset_s']-df.loc[10,'Independent_offset_s'])
        row['Forward_duration_shift_s']=row['Offset_shift_6_minus_10_s']-row['Onset_shift_6_minus_10_s']
        rows.append(row)
    compare=pd.DataFrame(rows)
    compare.to_csv(out/'02_Per_trial_6_vs_10_Comparisons.csv',index=False)
    # One participant contributes one mean for each muscle, then per-subject mean
    # across muscle conditions; do not treat 26 trials as independent subjects.
    percent_cols=[m+'_pct_6_vs_10' for m in METRICS]
    compare['Muscle']=compare.Condition.str.split().str[0]
    submus=compare.groupby(['Subject','Muscle'],as_index=False)[percent_cols].median()
    submus.to_csv(out/'03_Subject_muscle_median_changes.csv',index=False)
    subject=submus.groupby('Subject',as_index=False)[percent_cols].mean()
    subject.to_csv(out/'04_Subject_balanced_median_changes.csv',index=False)
    subjrows=[]
    for metric in METRICS:
        x=subject[metric+'_pct_6_vs_10'].dropna().to_numpy(dtype=float)
        subjrows.append({'Metric':metric,'N_subjects':len(x),'Median_pct_change_6_vs_10':float(np.median(x)),
                        'Q1_pct_change':float(np.quantile(x,.25)),'Q3_pct_change':float(np.quantile(x,.75)),
                        'Min_pct_change':float(np.min(x)),'Max_pct_change':float(np.max(x))})
    agg=pd.DataFrame(subjrows)
    agg.to_csv(out/'05_Summary_9subjects.csv',index=False)
    issues=compare.loc[(compare[['Onset_shift_6_minus_10_s','Offset_shift_6_minus_10_s']].abs()>.1).any(axis=1) | (~compare.Segmentation6_OK)]
    issues.to_csv(out/'06_Segmentation_shifts_over_100ms.csv',index=False)
    qc_pdf=out/'07_Exact_OpenSim_6_vs_10_Forward_Reach_QC.pdf'
    with PdfPages(qc_pdf) as pdf:
        for _,s in selection.iterrows():
            fname=out/'Trial_curves'/f'{profile_name(s)}.csv'
            if not fname.exists():continue
            d=pd.read_csv(fname)
            if len(d)<15:continue
            t=d.time_s.to_numpy(dtype=float)
            ix=np.flatnonzero(d.in_forward_ref10.astype(bool))
            if len(ix)<8:continue
            left,right=float(t[ix[0]]),float(t[ix[-1]])
            pad=max(.1,min(.25,(right-left)*.3))
            fig,axes=plt.subplots(4,1,figsize=(10.5,10.5),sharex=True)
            pairs=[('speed','3D speed (m/s)'),('accel','3D acceleration (m/s²)'),
                   ('signed_accel','Signed d(speed)/dt (m/s²)'),('jerk','3D jerk (m/s³)')]
            for ax,(name,label) in zip(axes,pairs):
                for fc,col in [(6,'#006e78'),(10,'#c45c17')]:
                    ax.plot(t,d[f'{name}_{fc}Hz'].to_numpy(dtype=float),lw=1.4,color=col,label=f'{fc} Hz')
                ax.axvspan(left,right,color='gray',alpha=.11)
                ax.axvline(float(t[np.flatnonzero(d.peak_ref10.astype(bool))[0]]),color='gray',lw=.85,ls='--')
                ax.set_ylabel(label)
                ax.grid(alpha=.2)
                ax.set_xlim(max(t[0],left-pad),min(t[-1],right+pad))
            axes[0].legend(ncol=2,frameon=False,loc='upper right')
            axes[-1].set_xlabel('Time (s)')
            fig.suptitle(f"{s.Subject} | {s.Condition} | Trial {int(s.Trial)} | {Path(s.Selected_MOT).name}\n"
                         'Corrected OpenSim; same 10-Hz-defined forward reach (shaded), peak (dashed)',fontsize=12)
            fig.tight_layout(rect=(0,0,1,.945))
            pdf.savefig(fig,dpi=160)
            plt.close(fig)
    # Summary chart comparing subject-level percentage sensitivity.
    fig,axs=plt.subplots(2,2,figsize=(11,7.5))
    for ax,metric,title in zip(axs.flat,
            ['Peak_speed_m_s','Peak_3D_accel_m_s2','Mean_3D_jerk_m_s3','Deceleration_slope_m_s2'],
            ['Peak 3D speed','Peak 3D acceleration','Mean 3D jerk','Deceleration slope']):
        key=metric+'_pct_6_vs_10'
        vals=subject[key].dropna().to_numpy(dtype=float)
        ax.boxplot([vals])
        ax.set_xticks([1]);ax.set_xticklabels(['6 vs 10 Hz'])
        ax.scatter(np.ones(len(vals)),vals,alpha=.8,s=26)
        ax.axhline(0,ls='--',lw=1,color='gray')
        ax.set_ylabel('Percent change (%)');ax.set_title(title)
        ax.grid(axis='y',alpha=.15)
    fig.suptitle('Experiment 2: Filter sensitivity by participant (n=9)',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.94])
    fig.savefig(out/'08_9_Subject_Sensitivity_Overview.png',dpi=200)
    plt.close(fig)
    summary={
        'N_trials':int(len(compare)),
        'N_subjects':int(compare.Subject.nunique()),
        'N_baseline_trials':int(sum(compare.Muscle=='Baseline')),
        'N_biceps_trials':int(sum(compare.Muscle=='Biceps')),
        'N_triceps_trials':int(sum(compare.Muscle=='Triceps')),
        'N_segmentation6_failures':int(sum(~compare.Segmentation6_OK)),
        'N_onset_or_offset_shifts_gt_100ms':int(((compare[['Onset_shift_6_minus_10_s','Offset_shift_6_minus_10_s']].abs()>.1).any(axis=1)).sum()),
        'Median_abs_onset_shift_s':float(compare.Onset_shift_6_minus_10_s.abs().median()),
        'Median_abs_offset_shift_s':float(compare.Offset_shift_6_minus_10_s.abs().median()),
        'Important':'Diagnostic signal sensitivity; 6 Hz cannot be declared superior from smaller amplitudes or smoothness alone. Visual review is required before selecting a primary cutoff.',
    }
    (out/'09_Interpretation_Guide.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('[SUMMARY] '+json.dumps(summary,indent=2),flush=True)
    print(f'[OUTPUT] {out}',flush=True)
    print('[REVIEW] Upload 05_Summary_9subjects.csv, 06_Segmentation_shifts_over_100ms.csv,',flush=True)
    print('         08_9_Subject_Sensitivity_Overview.png and 07_Exact_OpenSim_6_vs_10_Forward_Reach_QC.pdf',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest',type=Path,required=True,help='Confirmed local 27-trial source manifest')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--summary-only',action='store_true')
    args=ap.parse_args()
    if not 1<=args.workers<=4:ap.error('--workers must be 1..4')
    if args.limit<0:ap.error('--limit must be nonnegative')
    selection=REPO/'Data/1_Residual_Filter_Selection/Experiment_3/selected_trials.csv'
    selected=load_sources(args.manifest, selection, 27, 9, subset=True)
    counts=selected.assign(Muscle=selected.Condition.str.split().str[0]).groupby(['Subject','Muscle']).size()
    if len(counts)!=27 or not counts.eq(1).all() or set(counts.index.get_level_values('Muscle'))!={'Baseline','Biceps','Triceps'}:
        raise ValueError('Expected one baseline, biceps, and triceps trial per participant')
    args.out=check_output(args.out, selected)
    print(f'[SELECTION] {len(selected)} trials, {selected.Subject.nunique()} subjects, '
          f"{sum(selected.Condition.eq('Baseline'))} Baseline, "
          f"{sum(selected.Condition.str.startswith('Biceps'))} Biceps, "
          f"{sum(selected.Condition.str.startswith('Triceps'))} Triceps",flush=True)
    missing=selected[~selected.apply(lambda r:Path(r.Selected_MOT).is_file() and Path(r.OpenSim_model).is_file(),axis=1)]
    if args.preflight:
        for _,row in missing.head(12).iterrows():print(f'[MISSING] {row.Subject}: {row.Selected_MOT} / {row.OpenSim_model}')
        print(f'[PREFLIGHT] {len(selected)-len(missing)} paths complete; {len(missing)} missing',flush=True)
        return
    if len(missing):raise RuntimeError(f'{len(missing)} MOT/model paths unavailable: run --preflight')
    args.out.mkdir(parents=True,exist_ok=True)
    selection_path=args.out/'00_Selected_27_QC_Trials.csv'
    if selection_path.exists():
        old=pd.read_csv(selection_path)
        cols=['Subject','Condition','Trial','Selected_MOT']
        if not old[cols].equals(selected[cols]):
            raise RuntimeError('Selection differs from previous run. Use a NEW --out folder or same --seed.')
    else:
        selected.to_csv(selection_path,index=False)
    if not args.summary_only:
        todo=selected.iloc[:args.limit] if args.limit else selected
        tasks=[(g.to_dict('records'),str(args.out)) for _,g in todo.groupby('OpenSim_model',sort=True)]
        status=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(worker,task) for task in tasks]
            for future in as_completed(futures):status.extend(future.result())
        pd.DataFrame(status,columns=['Trial','Status','Error']).to_csv(args.out/'00_Latest_Run_Status.csv',index=False)
        fails=[x for x in status if x[1]=='FAILED']
        print(f'[COMPLETE] {len(status)} requested, {len(fails)} failed',flush=True)
        if fails:
            print('[STOP] Fix failures before interpreting results; previous valid outputs preserved.',flush=True)
    summaries(args.out,selected)


if __name__=='__main__':main()
