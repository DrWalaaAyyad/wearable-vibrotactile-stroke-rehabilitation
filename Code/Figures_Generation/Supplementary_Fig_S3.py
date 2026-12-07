"""Manuscript Experiments 1–3: IMU acceleration aligned to reach detection, plus logged stimulation events.
Internal source folders retain the original Experiment_1 and Experiment_2 numbering.
Requires anonymized IMU source datasets. Does not estimate nominal vibration times.
Reviewed trial roster filters each group; unavailable source pairs are reported, never imputed.
"""
from pathlib import Path
import argparse, re, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figure_inputs import ROOT, RUN_REL
# IDs verified against the participant roster (17 unique participants).
ID_TO_NAME = {f"subject{i}": f"subject{i}" for i in range(1,18)}
GROUPS = [
 ('A. Experiment 1 — Biceps',[(250,'Biceps 250 ms'),(330,'Biceps 330 ms'),(480,'Biceps 480 ms')], 'bicep'),
 ('B. Experiment 2 — Triceps',[(100,'Triceps 100 ms'),(250,'Triceps 250 ms'),(330,'Triceps 330 ms'),(480,'Triceps 480 ms')], 'tricep_both'),
 ('C. Experiment 3 — Biceps and triceps',[(100,'100 ms'),(330,'330 ms')], 'combined')]
# Panel C pools separate biceps and triceps trials, not simultaneous co-stimulation.
MANUSCRIPT_EXPERIMENT = {'bicep': 1, 'tricep_both': 2, 'combined': 3}
EXPECTED_PARTICIPANTS = {
    'bicep': {'subject'+str(i) for i in range(1,10)},
    'tricep_both': {'subject'+str(i) for i in (1,2,3,4,5,10,11,12,13)},
    'combined': {'subject'+str(i) for i in (1,3,5,8,10,14,15,16,17)},
}
GRID = np.arange(-1.,2.0001,.01)
DPI=600


def timestamp_seconds(s):
    try:
        st=str(s).strip()
        h,m,sec=st.split(':')
        return 3600*int(h)+60*int(m)+float(sec)
    except Exception:
        return np.nan


def read_roster(root):
    rosters={}
    for num in (1,2):
        p=root/RUN_REL/f'Experiment_{num}'/'01_all_trial_metrics_15.csv'
        if not p.is_file():
            raise FileNotFoundError(f'Reviewed trial roster missing: {p}')
        d=pd.read_csv(p,low_memory=False)
        need={'Subject','Condition','Trial'}
        if not need.issubset(d.columns):
            raise ValueError(f'{p} missing columns: {need-set(d.columns)}')
        d=d.dropna(subset=['Subject','Condition','Trial'])
        # Normalize spelling/case against the verified participant mapping.
        canonical = {name.casefold(): name for name in ID_TO_NAME.values()}
        d['Subject'] = d['Subject'].astype(str).str.strip().map(
            lambda name: canonical.get(name.casefold(), name))
        d['Condition'] = d['Condition'].astype(str).str.strip()
        d['Trial']=pd.to_numeric(d.Trial,errors='raise').astype(int)
        if d.duplicated(['Subject','Condition','Trial']).any():
            raise ValueError(f'Duplicate reviewed trial identifiers in {p}')
        rosters[num]=set(zip(d.Subject.astype(str),d.Condition.astype(str),d.Trial))
    return rosters


def find_pairs(folder):
    read={p.name[9:]:p for p in folder.glob('readings_*.csv')}
    trial={p.name[7:]:p for p in folder.glob('trials_*.csv')}
    return [(suffix,read[suffix],trial[suffix]) for suffix in sorted(read.keys()&trial.keys())]


def modality_from_suffix(suffix):
    s=suffix.lower()
    biceps = 'bicep' in s
    triceps = 'tricep' in s
    if biceps and triceps or re.search(r'(^|[_-])both([_-]|$)',s): return 'both'
    if biceps: return 'biceps'
    if triceps: return 'triceps'
    if 'combined' in s: return 'both'
    return None


def read_condition(s):
    s=str(s).lower()
    if 'maxsuperearly' in s or 'max_super_early' in s: return 100
    if 'superearly' in s or 'super_early' in s: return 250
    if 'early' in s: return 330
    if 'late' in s: return 480
    m=re.search(r'(?<!\d)(100|250|330|480)(?!\d)',s)
    return int(m.group(1)) if m else None


def get_group(exp,branch,subject,ms,modality):
    if exp==1:
        return f'{"Biceps" if branch=="bicep" else "Triceps"} {ms} ms'
    if modality in ('biceps','triceps'):
        return f'{modality.capitalize()} {ms} ms'
    # Simultaneous co-stimulation is not part of manuscript Experiment 3.
    return None


def load_data(data_root,rosters):
    results={('bicep',ms):[] for ms in (250,330,480)}
    results.update({('tricep_both',ms):[] for ms in (100,250,330,480)})
    results.update({('combined',ms):[] for ms in (100,330)})
    audit=[]
    for branch in ('bicep','tricep_both','combined'):
        imu_root=data_root/'IMULogs'/branch
        if not imu_root.is_dir():
            raise FileNotFoundError(f'Missing IMU folder: {imu_root}')
        exp=2 if branch=='combined' else 1
        for subdir in sorted(imu_root.glob('subject*')):
            if not subdir.is_dir(): continue
            sid=subdir.name.lower()
            subject=ID_TO_NAME.get(sid)
            if subject is None:
                audit.append(dict(Branch=branch, Subject_ID=sid, Status='UNKNOWN_SUBJECT_ID'))
                continue
            if sid not in EXPECTED_PARTICIPANTS[branch]:
                audit.append(dict(Branch=branch, Subject_ID=sid, Subject=subject,
                                  Status='NOT_IN_EXPECTED_COHORT'))
                continue
            for cond_dir in sorted(p for p in subdir.iterdir() if p.is_dir()):
                cond_ms=read_condition(cond_dir.name)
                for suffix,rd,tr in find_pairs(cond_dir):
                    if branch == 'tricep_both' and re.search(r'dur(\d+)', suffix.lower()) and int(re.search(r'dur(\d+)', suffix.lower()).group(1)) != 150:
                        continue  # Exp1 reviewed condition: original 150-ms stimulation duration only
                    modality=modality_from_suffix(suffix)
                    if branch=='bicep' and modality!='biceps': continue
                    if branch=='tricep_both' and modality!='triceps': continue
                    if branch=='combined' and modality not in ('biceps','triceps'):
                        # Do not mix ambiguous or co-stimulation records into separate-muscle trials.
                        audit.append(dict(Subject=subject,Folder=str(cond_dir),Session=suffix,Status='AMBIGUOUS_OR_NON_TARGET_MUSCLE'))
                        continue
                    try:
                        trials=pd.read_csv(tr)
                        reads=pd.read_csv(rd,usecols=['trial','python_ts','accel'])
                    except Exception as e:
                        audit.append(dict(Subject=subject,Session=suffix,Status='FILE_READ_ERROR',Detail=str(e)))
                        continue
                    if not {'trial','reach_detected_ts','vibration_started_ts','vibration_ended_ts'}.issubset(trials):
                        audit.append(dict(Subject=subject,Session=suffix,Status='MISSING_EVENT_COLUMNS'))
                        continue
                    reads['trial']=pd.to_numeric(reads.trial,errors='coerce')
                    reads['accel']=pd.to_numeric(reads.accel,errors='coerce')
                    reads['clock']=reads.python_ts.map(timestamp_seconds)
                    # Cache per-trial readings for one session; do not repeatedly read CSV for each trial.
                    grouped={int(k):g for k,g in reads.dropna(subset=['trial','accel','clock']).groupby('trial')}
                    for _,event in trials.iterrows():
                        entry=dict(Experiment=MANUSCRIPT_EXPERIMENT[branch],Source_experiment=exp,Branch=branch,Subject=subject,Subject_ID=sid,
                                   Session=suffix,Condition_folder=cond_dir.name,Trial=event.get('trial'))
                        try:
                            trial=int(event.trial)
                            ms=cond_ms or read_condition(event.get('delay_condition',''))
                            if pd.notna(event.get('target_delay_ms',np.nan)):
                                # The intended delay determines which panel the event belongs to.
                                ms=int(round(float(event.target_delay_ms)))
                            entry['Timing_ms']=ms
                            if ms is None or (branch,ms) not in results:
                                entry['Status']='NOT_A_FIGURE_CONDITION';audit.append(entry);continue
                            grp=get_group(exp,branch,subject,ms,modality)
                            entry['Reviewed_condition']=grp
                            if (subject,grp,trial) not in rosters[exp]:
                                entry['Status']='NOT_IN_REVIEWED_TRIALS';audit.append(entry);continue
                            if trial not in grouped:
                                entry['Status']='NO_IMU_READINGS';audit.append(entry);continue
                            detected=timestamp_seconds(event.reach_detected_ts)
                            start=timestamp_seconds(event.vibration_started_ts)
                            end=timestamp_seconds(event.vibration_ended_ts)
                            if not np.isfinite([detected,start,end]).all():
                                entry['Status']='INVALID_EVENT_TIMESTAMPS';audit.append(entry);continue
                            if end<start: end+=86400
                            g=grouped[trial]
                            t=g.clock.to_numpy(float)-detected
                            t[t<-43200]+=86400
                            t[t>43200]-=86400
                            y=g.accel.to_numpy(float)
                            keep=np.isfinite(t)&np.isfinite(y)
                            t=t[keep];y=y[keep]
                            ind=np.argsort(t);t=t[ind];y=y[ind]
                            distinct=np.r_[True,np.diff(t)>0] if len(t) else np.array([],bool)
                            t=t[distinct];y=y[distinct]
                            if len(t)<20 or t.min()>-0.7 or t.max()<1.5:
                                entry['Status']='INSUFFICIENT_SIGNAL_COVERAGE';audit.append(entry);continue
                            baseline=y[(t>=-.9)&(t<=-.15)]
                            if len(baseline)<5:
                                entry['Status']='INSUFFICIENT_BASELINE';audit.append(entry);continue
                            corrected=y-np.median(baseline)
                            curve=np.interp(GRID,t,corrected,left=np.nan,right=np.nan)
                            delay=start-detected
                            duration=end-start
                            if delay<0 or duration<=0 or delay>2 or duration>.5:
                                entry['Status']='EVENT_TIMING_OUTLIER';audit.append(entry);continue
                            results[(branch,ms)].append(dict(curve=curve,subject=subject,trial=trial,delay=delay,
                                                               duration=duration,modality=modality,condition=grp,session=suffix))
                            entry.update(Status='INCLUDED',Measured_delay_ms=round(1000*delay,2),
                                         Measured_vibration_ms=round(1000*duration,2))
                        except Exception as e:
                            entry.update(Status='ERROR',Detail=f'{type(e).__name__}: {e}')
                        audit.append(entry)
    return results,pd.DataFrame(audit)


def check_coverage(groups, rosters):
    """Compare actual plotted records with the reviewed roster, by muscle and participant."""
    rows=[]
    duplicates=[]
    for heading, conditions, branch in GROUPS:
        source_exp = 2 if branch == 'combined' else 1
        muscles = ('Biceps','Triceps') if branch == 'combined' else (
            ('Biceps',) if branch == 'bicep' else ('Triceps',))
        for ms, _ in conditions:
            vals = groups[(branch,ms)]
            for muscle in muscles:
                condition = f'{muscle} {ms} ms'
                for sid in sorted(EXPECTED_PARTICIPANTS[branch], key=lambda x:int(x[7:])):
                    subject = ID_TO_NAME[sid]
                    expected = {trial for name, cond, trial in rosters[source_exp]
                                if name == subject and cond == condition}
                    records = [v for v in vals if v['subject']==subject and v['condition']==condition]
                    observed = {v['trial'] for v in records}
                    repeated = sorted({v['trial'] for v in records
                                       if sum(w['trial']==v['trial'] for w in records)>1})
                    if repeated:
                        duplicates.append((heading,subject,condition,repeated))
                    missing = sorted(expected-observed)
                    rows.append(dict(Panel=heading, Subject_ID=sid, Subject=subject,
                                     Condition=condition, Timing_ms=ms,
                                     N_reviewed_trials=len(expected),
                                     N_unique_IMU_trials=len(observed),
                                     N_IMU_records=len(records),
                                     Missing_trial_IDs=';'.join(map(str,missing)),
                                     Duplicate_trial_IDs=';'.join(map(str,repeated)),
                                     Status=('NO_REVIEWED_TRIALS' if not expected else
                                             'DUPLICATE_IMU_RECORDS' if repeated else
                                             'MISSING_IMU_TRIALS' if missing else 'COMPLETE')))
    return pd.DataFrame(rows),duplicates


def create_plot(groups,out):
    fig=plt.figure(figsize=(17.2,10.2),facecolor='white')
    outer=fig.add_gridspec(3,1,height_ratios=[1,1,1],top=.93,bottom=.12,hspace=.74,left=.085,right=.985)
    blue='#367EC2'
    all_axes=[]
    for row,(heading,conditions,branch) in enumerate(GROUPS):
        sub=outer[row].subgridspec(1,len(conditions),wspace=.24)
        for col,(ms,_) in enumerate(conditions):
            ax=fig.add_subplot(sub[0,col]);all_axes.append(ax)
            vals=groups.get((branch,ms),[])
            if not vals:
                ax.text(.5,.5,'No verified IMU trials',ha='center',va='center',transform=ax.transAxes)
                ax.set_title(f'{ms} ms (n=0)',fontsize=11,fontweight='bold',color=blue)
            else:
                mat=np.vstack([r['curve'] for r in vals]);n=len(vals)
                mean=np.nanmean(mat,axis=0)
                sd=np.nanstd(mat,axis=0,ddof=1) if n>1 else np.zeros(len(GRID))
                avgdelay=np.mean([v['delay'] for v in vals]);avgdur=np.mean([v['duration'] for v in vals])
                ax.set_facecolor('#eef1f4')
                ax.axvspan(0,avgdelay,color='#e4d59c',alpha=.30)
                ax.axvspan(avgdelay,avgdelay+avgdur,color='#c98097',alpha=.19)
                ax.fill_between(GRID,mean-sd,mean+sd,color=blue,alpha=.16,lw=0)
                ax.plot(GRID,mean,color=blue,lw=1.65)
                ax.axvline(0,color='forestgreen',ls='--',lw=1.1)
                ax.axvline(avgdelay,color='red',ls='--',lw=1.1)
                ax.axvline(avgdelay+avgdur,color='purple',ls='--',lw=1.1)
                nsub=len(set(v['subject'] for v in vals))
                ax.set_title(f'{ms} ms (n={n} trials, {nsub} subjects)',fontsize=10,fontweight='bold',color=blue,pad=5)
                ax.text(.01,.98,f'Measured delay: {avgdelay*1000:.0f} ms  |  Vibration: {avgdur*1000:.0f} ms',
                        transform=ax.transAxes,va='top',ha='left',fontsize=7.0,
                        bbox=dict(boxstyle='round,pad=.16',facecolor='white',edgecolor='none',alpha=.78))
            ax.axhline(0,color='gray',alpha=.4,lw=.7)
            ax.set_xlim(-1,2)
            ax.tick_params(labelsize=8)
        # Heading centered above each row, using allocated row position
        top=max(a.get_position().y1 for a in all_axes[-len(conditions):])
        fig.text(.535,top+.023,heading,ha='center',va='bottom',fontsize=13,fontweight='bold')
    fig.text(.045,.525,'Baseline-corrected acceleration magnitude (m/s²)',rotation=90,
             ha='center',va='center',fontsize=11)
    fig.text(.535,.075,'Time relative to movement detection (s)',ha='center',fontsize=11)
    handles=[Patch(facecolor='#e4d59c',alpha=.5,label='Delay window'),
             Patch(facecolor='#c98097',alpha=.35,label='Vibration window'),
             Patch(facecolor=blue,alpha=.16,label='±1 SD'),
             Line2D([0],[0],color=blue,label='Mean'),
             Line2D([0],[0],color='forestgreen',ls='--',label='Detected (t=0)'),
             Line2D([0],[0],color='red',ls='--',label='Mean vib start'),
             Line2D([0],[0],color='purple',ls='--',label='Mean vib end')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.535,.015),ncol=7,
               frameon=False,fontsize=9)
    out.mkdir(parents=True,exist_ok=True)
    for ext in ('tiff','pdf','png'):
        options=dict(dpi=DPI if ext!='pdf' else 300,facecolor='white',bbox_inches='tight')
        if ext=='tiff': options['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(out/f'Supplementary_Fig_S3_Stimulation_Timing_Verification.{ext}',**options)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--data-root',type=Path,required=True,help='Anonymized source directory containing IMULogs')
    p.add_argument('--out',type=Path,default=None)
    args=p.parse_args()
    out=args.out or args.root/'generated_results'/'Supplementary_Fig_S3'
    rosters=read_roster(args.root)
    data,audit=load_data(args.data_root,rosters)
    out.mkdir(parents=True,exist_ok=True)
    audit.to_csv(out/'Acceleration_Timing_Trial_Audit.csv',index=False)
    coverage,duplicates=check_coverage(data,rosters)
    coverage.to_csv(out/'Acceleration_Timing_Participant_Coverage.csv',index=False)
    if duplicates:
        raise ValueError('Duplicate matched IMU records found. Inspect the participant coverage and trial audit CSVs; do not count repeated records as separate trials. '+str(duplicates[:5]))
    summary=[]
    for heading,conditions,branch in GROUPS:
        for ms,_ in conditions:
            group=data[(branch,ms)]
            summary.append({'Panel':heading,'Timing_ms':ms,'N_trials':len(group),
                            'N_subjects':len(set(v['subject'] for v in group)),
                            'N_expected_subjects':len(EXPECTED_PARTICIPANTS[branch]),
                            'N_reviewed_trials':int(coverage.loc[(coverage.Panel==heading)&(coverage.Timing_ms==ms),'N_reviewed_trials'].sum()),
                            'Mean_actual_delay_ms':np.mean([1000*v['delay'] for v in group]) if group else np.nan,
                            'Mean_vibration_duration_ms':np.mean([1000*v['duration'] for v in group]) if group else np.nan})
    pd.DataFrame(summary).to_csv(out/'Acceleration_Timing_Group_Summary.csv',index=False)
    create_plot(data,out)
    (out/'Provenance_and_Method.txt').write_text('Source: raw IMU accelerometer readings and IMU trials event logs. '
        'Per trial acceleration magnitude corrected by median at -0.9 to -0.15 seconds before IMU reach detection. '
        'Traces interpolated on [-1,2] s detection-centered grid; group mean +/- trial SD. '
        'Mean stimulation events computed from actual recorded timestamps, NOT nominal timings. '
        'Only subject, condition and trial identifiers present in the reviewed analysis are included. '
        'Manuscript Experiments 1 and 2 use the original Experiment_1 roster; manuscript Experiment 3 uses the original Experiment_2 roster. '
        'The original triceps branch is restricted to 150-ms sessions when duration is encoded in the filename. '
        'Panel C pools separate biceps and triceps stimulation trials at each timing. '
        'Missing trials are reported, never imputed. '
        'Inspect QC trial audit for missing coverage or unmatched IDs. '
        'IMU detection t=0 is NOT the same as reviewed OpenCap onset. '
        'Trial-level SD does not represent across-subject uncertainty.\n',encoding='utf-8')
    print('Output:',out)
    print(pd.DataFrame(summary).to_string(index=False))
    incomplete = coverage[coverage.Status!='COMPLETE']
    if not incomplete.empty:
        print('WARNING: incomplete IMU coverage; inspect Acceleration_Timing_Participant_Coverage.csv:')
        print(incomplete[['Panel','Subject_ID','Condition','N_reviewed_trials','N_unique_IMU_trials','Status']].to_string(index=False))
    print('QC statuses:',audit.Status.value_counts(dropna=False).to_dict() if len(audit) else 'NO DATA')

if __name__=='__main__': main()
