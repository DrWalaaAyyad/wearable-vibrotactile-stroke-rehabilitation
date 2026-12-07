#!/usr/bin/env python3
"""Biceps timing figure from reviewed Experiment 1 kinematics + historical vibration timestamps.

Reproduces three panels from the original biceps_timing_plot.py:
  (a) one representative single trial from ONE selected participant for each timing
  (b) normalized, pooled-trial hand-speed profiles for 250/330/480 ms
  (c) recorded/report-file vibration onset relative to the NEW peak-speed time

Scientific safeguards:
  * Uses ONLY the EXACT reviewed analysis run given by --run-dir.
  * Reads exact 6-Hz source traces using the de-identified fig1_trace_manifest.csv.
  * Requires actual vibration onset times; NEVER invents them from nominal delays.
  * Matches historical processed-trial timing by subject, condition, duration,
    original trial number; source-take suffix differences are explicitly audited.
  * Identifies the nine recovered suffixed recording takes separately from
    530 canonical-name recordings; does not manufacture stimulation times.
  * Verifies selected trial identities, reviewed reach times, source speed peaks,
    and that the required Experiment 1 Biceps cohort is complete.
  * No model refitting, no segment corrections, no source-data modification.
  * Default output is generated_results/Fig1_biceps_timing_plot.
  * Output is exploratory while the reviewed dataset's QC status remains pending.

Example:
 python Fig1_Biceps_Timing.py --trace-root path/to/traces --timing-csv path/to/timing.csv

Requires numpy, pandas, matplotlib, scipy (optional; not required for plotting).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_inputs import ROOT, RUN_REL, read_boundaries, boundary_path
RUN_NAME = "Reviewed_Run"
TIMINGS = (250, 330, 480)
CONDITIONS = [f"Biceps {x} ms" for x in TIMINGS]
SUBJECTS = {"subject1", "subject2", "subject3", "subject4", "subject5", "subject6", "subject7", "subject8", "subject9"}
SUBJECT_IDS = {
    "subject1": "subject1", "subject2": "subject2", "subject3": "subject3",
    "subject4": "subject4", "subject5": "subject5", "subject6": "subject6",
    "subject7": "subject7", "subject8": "subject8", "subject9": "subject9",
}
COLORS = {250: "#5FA8D3", 330: "#315FAE", 480: "#17336B"}
LINESTYLES={250:'-',330:'-',480:'-'}
GRID = np.linspace(0, 100, 201)


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--run-dir", type=Path,
                   help="Reviewed_Run input folder")
    p.add_argument("--trace-root", type=Path, required=True, help="Directory containing the anonymized traces listed in fig1_trace_manifest.csv")
    p.add_argument("--trace-manifest", type=Path, default=ROOT/"Data/Figures_Generation/fig1_trace_manifest.csv")
    p.add_argument("--timing-csv", type=Path, required=True,
                   help="Previous all_subjects_timing_with_vibration.csv with per-trial ABSOLUTE vib_start_s")
    p.add_argument("--output-dir", type=Path,
                   help="New output directory. By default: generated_results/Fig1_biceps_timing_plot")
    p.add_argument("--preview-png", action="store_true",
                   help="Accepted for compatibility; previews are always saved with the TIFF and PDF")
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--verify-only", action="store_true",
                   help="Check all matching/kinematic values and write audit CSV, without plotting")
    p.add_argument("--allow-unmatched-timing", action="store_true",
                   help="Deprecated compatibility flag; all original trial-number matches are now required")
    return p.parse_args()


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).casefold())


def subject_name(s):
    key = norm(s)
    mapped = SUBJECT_IDS.get(key)
    if mapped:
        return mapped
    for name in SUBJECTS:
        if norm(name) == key:
            return name
    return None


def condition_from_legacy(muscle, timing):
    mus = norm(muscle)
    if mus not in ("bicep", "biceps"):
        return None
    tt = norm(timing)
    if tt in ("superearly", "250", "biceps250ms"):
        return "Biceps 250 ms"
    if tt in ("early", "330", "biceps330ms"):
        return "Biceps 330 ms"
    if tt in ("late", "480", "biceps480ms"):
        return "Biceps 480 ms"
    return None


def source_stem(name):
    """Canonicalize one exact take identifier without collapsing numeric separators.

    Examples:
        Subject2_bicep_Early_150_1_3.csv -> early_1_3
        Early_13.mot                     -> early_13
        SuperEarly_11.mot                -> superearly_11

    These MUST remain distinct. A broad alphanumeric-only normalizer would
    conflate different recorded takes (notably subject2's sessions).
    """
    stem = Path(str(name).replace("\\", "/")).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    # Peel only the documented historical OpenCap-export wrapper.
    m = re.fullmatch(
        r"(?:subject[0-9]+_)?biceps?_(maxsuperearly|superearly|early|late)_150_(.+)",
        stem)
    if m:
        return m.group(1) + "_" + m.group(2)
    return stem


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(df, cols, label):
    missed = set(cols).difference(df.columns)
    if missed:
        raise ValueError(f"{label}: missing columns {sorted(missed)}. Available: {list(df.columns)}")


def read_sources(run: Path, root: Path, manifest: Path, trace_root: Path):
    qc = run / "00_REVIEWED_BOUNDARIES_QC_PENDING.json"
    metric_file = run / "Experiment_1" / "01_all_trial_metrics_15.csv"
    meta = json.loads(qc.read_text(encoding="utf-8"))
    if meta.get("classification") != "EXPLORATORY_QC_PENDING_NOT_FINAL_VALIDATED":
        raise ValueError("Unexpected reviewed-run QC classification")
    if {int(x["experiment"]): int(x["changed_boundaries"]) for x in meta["segmentation_sources"]} != {1:3,2:0}:
        raise ValueError("Unexpected reviewed-boundary version")
    trial = pd.read_csv(metric_file)
    bounds = read_boundaries(root, 1).rename(columns={"Analysis_trial":"Trial"})
    key = ["Subject","Condition","Trial"]
    paired = trial[key+["Onset_s","Offset_s"]].merge(bounds[key+["Onset_s","Offset_s"]],on=key,how="outer",validate="one_to_one",indicator=True)
    if len(paired)!=1256 or not paired._merge.eq("both").all(): raise ValueError("Boundary/metric identities differ")
    for field in ("Onset_s","Offset_s"):
        if not np.allclose(paired[field+"_x"],paired[field+"_y"],atol=1e-6,rtol=0): raise ValueError("Boundary mismatch")
    focused=trial[trial.Condition.isin(CONDITIONS)].merge(pd.read_csv(manifest),on=key,how="outer",validate="one_to_one",indicator=True)
    if len(focused)!=539 or not focused._merge.eq("both").all() or set(focused.Subject)!=SUBJECTS:
        raise ValueError("Expected 539 Biceps trials with exact trace identities")
    focused=focused.drop(columns="_merge")
    focused["_subject"]=focused.Subject.map(subject_name)
    focused["_stem"]=focused.Selected_stem.map(source_stem)
    if not focused._stem.eq(focused.Selected_MOT.map(source_stem)).all(): raise ValueError("Selected take mismatch")
    trace_root=trace_root.resolve()
    def locate(rel):
        p=(trace_root/rel).resolve()
        if not p.is_relative_to(trace_root): raise ValueError("Trace path escapes trace root")
        return str(p)
    focused["Combined3D_CSV"]=focused.trace_file.map(locate)
    return focused, {"trial_metrics_sha256":sha256(metric_file),"boundaries_sha256":sha256(boundary_path(root,1)),"trace_manifest_sha256":sha256(manifest),"qc_pending":True}


def read_legacy_timing(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Original timing-with-vibration CSV not found: {path}")
    old = pd.read_csv(path, low_memory=False)
    old.columns = old.columns.str.strip()
    require(old, ["subject", "muscle", "condition", "duration", "trial", "file_name", "vib_start_s"],
            "Original vibration-onset table")
    # Absolute onset timestamps from original recording are the only acceptable source.
    d = old.copy()
    d["_subject"] = d.subject.map(subject_name)
    d["Condition"] = [condition_from_legacy(m, c) for m,c in zip(d.muscle, d.condition)]
    d = d[d.Condition.isin(CONDITIONS)].copy()
    d["duration"] = pd.to_numeric(d.duration, errors="coerce")
    d = d[d.duration.eq(150)].copy()
    d["trial"] = pd.to_numeric(d.trial, errors="coerce")
    if d.trial.isna().any() or not np.all(d.trial == d.trial.astype(int)):
        raise ValueError("Historical Biceps timing rows have invalid trial identifiers")
    d["trial"] = d.trial.astype(int)
    d["vib_start_s"] = pd.to_numeric(d.vib_start_s, errors="coerce")
    d["_stem"] = d.file_name.map(source_stem)
    if d._subject.isna().any() or d.vib_start_s.isna().any() or not np.isfinite(d.vib_start_s.to_numpy(float)).all():
        bad = d[d._subject.isna() | ~np.isfinite(d.vib_start_s.to_numpy(float))]
        raise ValueError(f"Unusable source timing rows (unknown subject or missing vib_start_s): {len(bad)}")
    # Legacy rows use PROCESSED OpenCap filenames: e.g.
    # subject2_bicep_early_150_1.csv. A selected MOT can be Early_1_3.
    # Both refer to original trial number 1, not the same filename.
    expected = d.apply(lambda r: {"Biceps 250 ms": "superearly",
                                    "Biceps 330 ms": "early",
                                    "Biceps 480 ms": "late"}[r["Condition"]]
                       + "_" + str(int(r["trial"])), axis=1)
    if not d["_stem"].eq(expected).all():
        bad=d.loc[~d["_stem"].eq(expected), ["subject","Condition","trial","file_name"]]
        raise ValueError("Historical processed timing filename disagrees with its recorded trial index: "
                         +str(bad.head(10).to_dict("records")))
    key=["_subject","Condition","trial"]
    if d.duplicated(key).any():
        raise ValueError("Historical vibration table contains ambiguous duplicate subject/condition/trial keys")
    return d[key+["_stem","file_name","vib_start_s"]].rename(
        columns={"trial":"Trial","_stem":"historical_processed_stem"}), {
        "timing_csv":str(path), "timing_sha256":sha256(path)}


def pair_sources(reviewed, old_timing):
    key=["_subject","Condition","Trial"]
    # There is ONE selected take per reviewed original trial. Do not strip the
    # suffix to JOIN; only use it to classify the audit after matching by trial.
    m=reviewed.merge(old_timing,on=key,how="left",validate="one_to_one",indicator=True)
    if not m["_merge"].eq("both").all():
        bad=m.loc[m["_merge"].ne("both"),key+["Selected_MOT"]]
        raise ValueError("Historical vibration table has no matching original trial for "
                         +str(bad.to_dict("records")))
    m["status"]=np.where(m["_stem"].eq(m["historical_processed_stem"]),
        "MATCHED_CANONICAL_TRIAL", "RECOVERED_RETAINED_TAKE_SUFFIX")
    # Only suffix-only differences can be recovered via original trial number.
    is_suffix=m.apply(lambda r: re.fullmatch(
        re.escape(str(r["historical_processed_stem"]))+r"_\d+",str(r["_stem"])) is not None,axis=1)
    bad=m[(m.status=="RECOVERED_RETAINED_TAKE_SUFFIX") & ~is_suffix]
    if not bad.empty:
        raise ValueError("Unexpected source stem differs from processed trial identity beyond take suffix: "
                         +str(bad[key+["_stem","historical_processed_stem"]].to_dict("records")))
    m["timing_ms"]=m.Condition.str.extract(r"(\d+) ms").astype(int)
    m["vibration_inside_reviewed_reach"]=(m.vib_start_s>=m.Onset_s)&(m.vib_start_s<=m.Offset_s)
    aud_cols=["Subject","Condition","Trial","Selected_MOT","Selected_stem",
              "historical_processed_stem","file_name","Onset_s","Offset_s",
              "_peak_time_absolute_s","vib_start_s","vibration_inside_reviewed_reach","status"]
    return m,m[aud_cols].copy()


def load_and_normalize(m):
    # pandas.itertuples renames leading-underscore fields (_peak_time_absolute_s);
    # give that input a conventional identifier first.
    m = m.rename(columns={"_peak_time_absolute_s": "peak_time_absolute_s"})
    rows=[]; failures=[]
    for r in m.itertuples(index=False):
        subject = r.Subject; condition = r.Condition; trialid=int(r.Trial)
        file = Path(r.Combined3D_CSV)
        try:
            if not file.is_file():
                raise FileNotFoundError(str(file))
            if sha256(file).lower() != str(r.CombinedCSV_SHA256).lower():
                raise ValueError("6-Hz trace SHA256 differs from reviewed source")
            cols = pd.read_csv(file, usecols=["time", "hand_speed_m_s"])
            cols["time"] = pd.to_numeric(cols.time, errors="coerce")
            cols["hand_speed_m_s"] = pd.to_numeric(cols.hand_speed_m_s, errors="coerce")
            cols = cols.dropna().sort_values("time").drop_duplicates("time")
            t = cols.time.to_numpy(float)
            v = cols.hand_speed_m_s.to_numpy(float)
            onset,offset=float(r.Onset_s),float(r.Offset_s)
            if len(t)<6 or np.any(np.diff(t)<=0):
                raise ValueError("Insufficient or nonincreasing time samples")
            if onset < t[0]-.002 or offset > t[-1]+.002:
                raise ValueError("Reviewed boundaries outside actual source time grid")
            include = (t>=onset-.00051)&(t<=offset+.00051)
            seg_t = t[include]; seg_v = v[include]
            if len(seg_t)<6 or np.any(~np.isfinite(seg_v)):
                raise ValueError("Invalid segment")
            peak_index = int(np.argmax(seg_v))
            peak_t = float(seg_t[peak_index]); peak_speed=float(seg_v[peak_index])
            if peak_index in (0, len(seg_v)-1):
                raise ValueError("Peak at segment boundary")
            if abs(peak_t-float(r.peak_time_absolute_s))>.0012 or abs(peak_speed-float(r.peak_speed))>1e-5:
                raise ValueError("Source trace does not reproduce reviewed trial's peak speed/time")
            # A missing legacy timing match is NOT grounds to omit the reviewed
            # 6-Hz speed trace. Keep its curve for the group profile, but never
            # assign the timestamp from a similarly numbered, different take.
            timing_matched = str(r.status) in ("MATCHED_CANONICAL_TRIAL", "RECOVERED_RETAINED_TAKE_SUFFIX") and pd.notna(r.vib_start_s)
            stim = float(r.vib_start_s) if timing_matched else np.nan
            if timing_matched and not t[0] <= stim <= t[-1]:
                raise ValueError("Historical vib_start_s outside recording time range; clock alignment uncertain")

            # Match reviewed segment's sampled speed values to the SAME metric extraction.
            # Linear interpolation at endpoints avoids extending constant values outside the sampled segment.
            xp = np.r_[0.0, (seg_t-onset)/(offset-onset)*100., 100.0]
            yp = np.r_[np.interp(onset,t,v), seg_v, np.interp(offset,t,v)]
            uniq,ui=np.unique(xp,return_index=True)
            curve=np.interp(GRID, uniq, yp[ui])
            rows.append(dict(Subject=subject, Condition=condition, Trial=trialid,
                timing_ms=int(r.timing_ms), Selected_MOT=str(r.Selected_MOT),
                selected_stem=str(r.Selected_stem),
                old_file_name=str(r.file_name) if timing_matched else "",
                timing_match_status=str(r.status),
                Combined3D_CSV=str(file), onset_s=onset, offset_s=offset,
                peak_speed_time_s=peak_t, peak_speed_m_s=peak_speed,
                vib_start_s=stim, stim_after_onset_s=stim-onset,
                stim_rel_peak_s=stim-peak_t,
                stim_pct_reach=(stim-onset)/(offset-onset)*100.,
                vib_inside_reach=onset<=stim<=offset, curve=curve))
        except Exception as exc:
            failures.append(dict(Subject=subject,Condition=condition,Trial=trialid,reason=str(exc)))
    return rows, pd.DataFrame(failures,columns=["Subject","Condition","Trial","reason"])


def representative(rows):
    profiles = {k: np.mean(np.stack([r["curve"] for r in rows if r["timing_ms"]==k]),axis=0)
                for k in TIMINGS}
    subjectset = set.intersection(*[set(r["Subject"] for r in rows if r["timing_ms"]==k) for k in TIMINGS])
    if subjectset != SUBJECTS:
        raise ValueError(f"Selected timing set lacks subjects: {sorted(SUBJECTS-subjectset)}")
    timing_subjects = set.intersection(*[
        set(r["Subject"] for r in rows if r["timing_ms"] == ms and np.isfinite(r["vib_start_s"]))
        for ms in TIMINGS])
    if timing_subjects != SUBJECTS:
        raise ValueError(f"Not every Biceps subject has verified timing in each condition: "
                         f"{sorted(SUBJECTS-timing_subjects)}")
    # Faithful to historical algorithm: subject with lowest sum of normalized curve RMSEs.
    choices=[]
    for sub in sorted(subjectset):
        score=0.0
        for ms in TIMINGS:
            group=[r["curve"] for r in rows if r["Subject"]==sub and r["timing_ms"]==ms]
            submean=np.mean(np.stack(group), axis=0)
            scale=max(float(np.ptp(profiles[ms])),1e-12)
            score+=float(np.sqrt(np.mean((submean-profiles[ms])**2))/scale)
        choices.append((score,sub))
    choices.sort()
    chosen=choices[0][1]
    picks={}
    for ms in TIMINGS:
        pool=[r for r in rows if r["Subject"]==chosen and r["timing_ms"]==ms
              and np.isfinite(r["vib_start_s"])]
        scale=max(float(np.ptp(profiles[ms])),1e-12)
        picks[ms]=min(pool,key=lambda r:float(np.sqrt(np.mean((r["curve"]-profiles[ms])**2))/scale))
    return profiles, picks, chosen, pd.DataFrame(choices,columns=["total_normalized_RMSE","Subject"])


def create_figure(rows, profiles, picks, outpath, dpi):
    fig=plt.figure(figsize=(10.8,4.3),facecolor="white")
    gs=fig.add_gridspec(1,3,width_ratios=[1.05,1.22,.96],wspace=.36,
                        left=.075,right=.985,bottom=.16,top=.87)
    a=fig.add_subplot(gs[0]);b=fig.add_subplot(gs[1]);c=fig.add_subplot(gs[2])
    for ms in TIMINGS:
        color=COLORS[ms]
        p=picks[ms]
        a.plot(GRID,p["curve"],color=color,lw=1.8,ls=LINESTYLES[ms],label=f"{ms} ms")
        a.axvline(p["stim_pct_reach"],color=color,ls=":",lw=1.2)
        b.plot(GRID,profiles[ms],color=color,lw=1.9,ls=LINESTYLES[ms],label=f"{ms} ms")
        observed=[r["stim_pct_reach"] for r in rows if r["timing_ms"]==ms
                  and np.isfinite(r["stim_pct_reach"])]
        if not observed:
            raise ValueError(f"No verified vibration-onset records for Biceps {ms} ms")
        b.axvline(float(np.mean(observed)),color=color,ls=":",lw=1.2)
    for ax,txt in ((a,"(a)  Representative trials"),(b,"(b)  Group-averaged profiles")):
        ax.set_title(txt,fontsize=12,fontweight="semibold",pad=13,loc="left")
        ax.set_xlabel("Normalized reach duration (%)",fontsize=10)
        ax.set_ylabel("Hand speed (m/s)",fontsize=10)
        ax.set_xlim(0,100);ax.set_xticks([0,20,40,60,80,100]);ax.grid(False)
        ax.tick_params(labelsize=9)
    ymax=max(a.get_ylim()[1],b.get_ylim()[1])
    a.set_ylim(0,ymax);b.set_ylim(0,ymax)
    a.legend(frameon=False,fontsize=9,loc="upper right")
    b.legend(frameon=False,fontsize=9,loc="upper right")
    jitter=np.random.default_rng(42)
    arrays=[np.asarray([r["stim_rel_peak_s"] for r in rows if r["timing_ms"]==ms
                         and np.isfinite(r["stim_rel_peak_s"])]) for ms in TIMINGS]
    vio=c.violinplot(arrays,positions=range(1,4),widths=.82,showmeans=False,showmedians=False,showextrema=False)
    for body,ms in zip(vio['bodies'],TIMINGS):
        body.set_facecolor(COLORS[ms]);body.set_edgecolor('#555555');body.set_alpha(.65)
    c.boxplot(arrays,positions=range(1,4),widths=.23,patch_artist=True,showfliers=False,
              boxprops={'facecolor':'white','alpha':.78,'edgecolor':'black'},
              medianprops={'color':'black','linewidth':1.1},
              capprops={'color':'black'},whiskerprops={'color':'black'})
    for pos,(arr,ms) in enumerate(zip(arrays,TIMINGS),start=1):
        jit=np.clip(jitter.normal(0,.055,len(arr)),-.16,.16)
        c.scatter(pos+jit,arr,s=12,color='#333333',alpha=.40,zorder=2,edgecolors='none')
        c.scatter(pos,float(np.mean(arr)),s=58,color='red',edgecolors='white',linewidth=.8,zorder=5)
    c.axhline(0,color='#777777',linestyle='--',lw=.9)
    c.set_xlim(.45,3.55);c.set_xticks([1,2,3],['250 ms','330 ms','480 ms'])
    c.set_ylabel("Timing relative to peak speed (s)",fontsize=10)
    c.set_title("(c)  Stimulation timing",fontsize=12,fontweight="semibold",loc="left",pad=13)
    c.tick_params(labelsize=9);c.grid(False)
    # Preserve original comparison scale if observed points fit. Otherwise do NOT clip silently.
    lim=max(.5, np.ceil(max(abs(float(np.nanmin(np.concatenate(arrays)))),
                               abs(float(np.nanmax(np.concatenate(arrays))))) * 10.)/10.)
    c.set_ylim(-lim,lim)
    outpath.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(outpath.with_suffix('.tiff'),format='tiff',dpi=dpi,
                pil_kwargs={'compression':'tiff_lzw'},facecolor='white')
    fig.savefig(outpath.with_suffix('.png'),dpi=230,facecolor='white')
    fig.savefig(outpath.with_suffix('.pdf'),facecolor='white')
    plt.close(fig)



def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

def main():
    args=get_args()
    if args.dpi<150 or args.dpi>1200:
        raise ValueError('DPI must be 150..1200')
    run=args.run_dir if args.run_dir else args.root/RUN_REL
    reviewed,info=read_sources(run.resolve(), args.root, args.trace_manifest, args.trace_root)
    if args.timing_csv is None:
        raise FileNotFoundError("Please supply the earlier per-trial vibration timing file explicitly with "
            "--timing-csv '...\\all_subjects_timing_with_vibration.csv'. "
            "The 15-outcome tables do not contain vibration onset timestamps; "
            "nominal 250/330/480 ms delays must NOT be substituted.")
    old,oldinfo=read_legacy_timing(args.timing_csv.resolve())
    out=(args.output_dir if args.output_dir else
         args.root/'generated_results'/'Fig1_biceps_timing_plot')
    out=out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print('[SOURCE]',run)
    print('[VIB TIMING]',args.timing_csv)
    print('[OUTPUT]',out)
    joined,audit=pair_sources(reviewed,old)
    audit.to_csv(out/'01_Source_Timing_Match_Audit.csv',index=False)
    recovered=joined.loc[joined.status.eq("RECOVERED_RETAINED_TAKE_SUFFIX")]
    recovered[["Subject","Condition","Trial","Selected_stem","Selected_MOT",
               "file_name","historical_processed_stem","vib_start_s","Onset_s","Offset_s",
               "vibration_inside_reviewed_reach","status"]].to_csv(
        out/'01b_Recovered_Take_Suffix_Mapping_Audit.csv',index=False)
    print(f"[MATCH] {len(joined)-len(recovered)} canonical trials; "
          f"{len(recovered)} suffixed retained takes recovered by original trial number")
    if len(recovered)!=9:
        print(f"[QC NOTICE] Expected 9 take-suffix mismatches in this exact reviewed run, got {len(recovered)}")
    outside=joined.loc[~joined.vibration_inside_reviewed_reach]
    outside[["Subject","Condition","Trial","Selected_stem","vib_start_s",
             "Onset_s","Offset_s","status"]].to_csv(out/'01c_Vibration_Outside_Reviewed_Reach.csv',index=False)
    if not outside.empty:
        print(f"[QC WARNING] {len(outside)} recorded vibration starts fall outside reviewed reach windows; "
              "see 01c_Vibration_Outside_Reviewed_Reach.csv")
    rows,fail=load_and_normalize(joined)
    fail.to_csv(out/'02_Kinematic_Verification_Failures.csv',index=False)
    if not fail.empty:
        raise ValueError(f"{len(fail)} kinematic files failed verification; no plot produced. See {out}")
    if len(rows)!=539 or {r['Subject'] for r in rows}!=SUBJECTS:
        raise ValueError(f"Incomplete reviewed Biceps dataset: {len(rows)} trials")
    n_verified_timing=sum(np.isfinite(r['vib_start_s']) for r in rows)
    print(f"[PROFILES] {len(rows)} reviewed Biceps speed profiles")
    print(f"[TIMING] {n_verified_timing} original-trial-matched vibration timestamps "
          f"({len(rows)-n_verified_timing} unavailable for timing panels)")
    profiles,picks,selected,subject_scores=representative(rows)
    subject_scores.to_csv(out/'03_Representative_Subject_Scores.csv',index=False)
    pd.DataFrame([{k:v for k,v in r.items() if k!='curve'} for r in rows]).to_csv(
        out/'04_Trial_Timing_and_Reviewed_Kinematics.csv',index=False)
    pd.DataFrame([{k:v for k,v in picks[ms].items() if k!='curve'} for ms in TIMINGS]).to_csv(
        out/'05_Representative_Trials.csv',index=False)
    summary=[]
    for ms in TIMINGS:
        group=[r for r in rows if r['timing_ms']==ms]
        timed=[r for r in group if np.isfinite(r['vib_start_s'])]
        summary.append(dict(timing_ms=ms,n_speed_profiles=len(group),
           n_timing_matched=len(timed), n_timing_unmatched=len(group)-len(timed),
           n_subjects=len(set(r['Subject'] for r in group)),
           mean_actual_stim_position_pct=float(np.mean([r['stim_pct_reach'] for r in timed])),
           sd_actual_stim_position_pct=float(np.std([r['stim_pct_reach'] for r in timed],ddof=1)),
           mean_vibration_relative_to_peak_s=float(np.mean([r['stim_rel_peak_s'] for r in timed])),
           sd_vibration_relative_to_peak_s=float(np.std([r['stim_rel_peak_s'] for r in timed],ddof=1)),
           n_vibration_before_onset=sum(r['stim_after_onset_s']<0 for r in timed),
           n_vibration_after_reach=sum(r['vib_start_s']>r['offset_s'] for r in timed)))
    pd.DataFrame(summary).to_csv(out/'06_Biceps_Timing_Summary.csv',index=False)
    (out/'00_Provenance_and_QC.json').write_text(json.dumps({**info,**oldinfo,
        'analysis':'reviewed_biceps_timing_figure',
        'n_reviewed_speed_trials':len(rows),'n_original_trial_vibration_timing_matches':n_verified_timing,
        'n_recovered_take_suffix_matches':len(recovered),
        'unmatched_vibration_records_NOT_imputed':len(rows)-n_verified_timing,
        'representative_subject':selected,'primary_selection':'subject, condition, original trial number (historical processed-trial synchronization)',
        'reported_vibration_timestamps_reused_from_original_table':True,
        'historical_synchronization_method':'IMU gyroscope / OpenCap hand-speed cross-correlation',
        'historical_correlation_quality_not_recorded':True,
        'n_onsets_outside_reviewed_reach':len(outside),
        'absolute_timestamp_sync_requires_independent_confirmation':True,
        'figure_is_exploratory_QC_pending':True,
        'color_palette':COLORS},indent=2, default=_json_default),encoding='utf-8')
    if args.verify_only:
        print(f'[VERIFY COMPLETE] {len(rows)} reviewed speed profiles; '
              f'{n_verified_timing} original-trial vibration matches. No figure produced.')
        return
    path=out/'Fig1_biceps_timing_plot'
    create_figure(rows,profiles,picks,path,args.dpi)
    print(f'[COMPLETE] Biceps figure saved: {path.with_suffix(".tiff")}')
    print(f'[PREVIEW] {path.with_suffix(".png")}')
    print('[CAUTION] Reported vibration-onset timestamps were imported from the old table; '
          'confirm same recording-time reference and actual-delivery status before manuscript use.')

if __name__=='__main__':
    main()
