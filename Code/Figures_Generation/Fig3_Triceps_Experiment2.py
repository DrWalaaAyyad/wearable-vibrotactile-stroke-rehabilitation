#!/usr/bin/env python3
"""FIGURE 4 — Experiment 1 Triceps: three key kinematic outcomes.

Creates ONE publication-oriented 3-panel figure:
  (a) Peak-to-end duration
  (b) Peak speed
  (c) Minimum tangential acceleration

Each panel shows all four Experiment 1 Triceps timing conditions
(100, 250, 330, 480 ms), with trial distributions above and paired
participant means below, matching the finalized Biceps figure style.

DEFAULT bracket policy (--brackets nominal): display all planned contrasts
with raw P < 0.05 for each metric. FDR-significant comparisons use solid
black brackets; nominal-only comparisons use dashed gray brackets.

Other options:
  --brackets fdr      all FDR-significant within-Triceps contrasts
  --brackets nominal  all raw P < 0.05 within-Triceps contrasts
  --brackets all      all six planned within-Triceps contrasts
  --brackets none     no brackets

The displayed P and P_adj values are READ from the existing order-adjusted
LMM contrasts, NOT recalculated. No LOSO or participant-support labels appear
on the figure; report them in Supplementary Table S2.

INPUTS (read-only):
  Data/3_Statistical_Analysis_Code/Reviewed_Run/
    00_REVIEWED_BOUNDARIES_QC_PENDING.json
    Experiment_1\\01_all_trial_metrics_15.csv
    Experiment_1\\23_order_contrasts.csv
  Data/2_Onset_Offset/Experiments_1_and_2/02_Onset_Offset_ALL_TRIALS.csv

Outputs in a NEW timestamped generated_results/Fig3_Triceps_Experiment2_* directory:
  Fig3_Triceps_Experiment2.tiff  (LZW-compressed, default 600 dpi)
  Fig3_Triceps_Experiment2.png   (if --preview-png)
  Figure3_Data_Audit.json

WARNING: The source run remains EXPLORATORY/QC pending. This drawing code
neither validates the full segmentation nor authorizes final inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_inputs import ROOT as DEFAULT_ROOT, RUN_REL, boundary_path, read_boundaries
SOURCE_RUN = "Reviewed_Run"
GROUP = "Exp1_Triceps_9"
CONDITIONS = ["Triceps 100 ms", "Triceps 250 ms", "Triceps 330 ms", "Triceps 480 ms"]
EXPECTED_COUNTS = {
    "Triceps 100 ms": 179,
    "Triceps 250 ms": 179,
    "Triceps 330 ms": 180,
    "Triceps 480 ms": 179,
}
COLORS = ["#F4C38C", "#ECAA6E", "#DB9957", "#AF713D"]
METRICS = [
    ("peak_end_duration", "Peak-to-end duration", "Peak-to-end duration (s)"),
    ("peak_speed", "Peak speed", "Peak speed (m/s)"),
    ("min_acceleration", "Minimum acceleration", "Minimum tangential acceleration (m/s²)"),
]
FILES = {
    "metadata": "00_REVIEWED_BOUNDARIES_QC_PENDING.json",
    "trials": "Experiment_1/01_all_trial_metrics_15.csv",
    "contrasts": "Experiment_1/23_order_contrasts.csv",
    "boundaries": "Experiment_1/00_onset_offset_rows_used.csv",
}


def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--run-dir", type=Path, default=None,
                   help="Exact reviewed Run_* folder; no automatic newer-run selection")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="New, nonexisting output directory")
    p.add_argument("--brackets", choices=("focus", "fdr", "nominal", "all", "none"),
                   default="nominal", help="Default: show all raw P < 0.05; solid if FDR significant, dashed if nominal-only")
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--preview-png", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    return p.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_verified_inputs(run, root):
    paths = {key: run / rel for key, rel in FILES.items()}
    paths["boundaries"] = boundary_path(root, 1)
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} input: {path}")
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    if meta.get("classification") != "EXPLORATORY_QC_PENDING_NOT_FINAL_VALIDATED":
        raise ValueError("Unexpected run QC classification: manually verify provenance")
    sources = meta.get("segmentation_sources", [])
    if {int(s["experiment"]): int(s["changed_boundaries"]) for s in sources} != {1: 3, 2: 0}:
        raise ValueError("Not the reviewed boundary set (3 Exp1 changes, 0 Exp2)")

    all_trials = pd.read_csv(paths["trials"], low_memory=False)
    bounds = read_boundaries(root, 1)
    contrasts = pd.read_csv(paths["contrasts"], low_memory=False)
    required_trials = {"Subject", "Condition", "Trial", "Onset_s", "Offset_s"} | {m[0] for m in METRICS}
    required_bounds = {"Subject", "Condition", "Analysis_trial", "Onset_s", "Offset_s"}
    required_contrasts = {"metric_key", "analysis_group", "condition_A", "condition_B",
                          "p_raw", "p_adj", "estimate_A_minus_B", "model_order_adjusted"}
    for name, frame, needed in (
        ("trial metrics", all_trials, required_trials),
        ("segmentation audit", bounds, required_bounds),
        ("planned contrasts", contrasts, required_contrasts),
    ):
        missing = needed - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
    if len(all_trials) != 1256 or len(bounds) != 1256:
        raise ValueError("Expected 1,256 Exp1 records in both source tables")
    if all_trials.duplicated(["Subject", "Condition", "Trial"]).any():
        raise ValueError("Duplicate trial IDs in metric input")
    if bounds.duplicated(["Subject", "Condition", "Analysis_trial"]).any():
        raise ValueError("Duplicate trial IDs in boundary input")
    joined = all_trials[["Subject", "Condition", "Trial", "Onset_s", "Offset_s"]].merge(
        bounds[["Subject", "Condition", "Analysis_trial", "Onset_s", "Offset_s"]],
        left_on=["Subject", "Condition", "Trial"],
        right_on=["Subject", "Condition", "Analysis_trial"],
        suffixes=("_metrics", "_reviewed"), validate="one_to_one", indicator=True,
        how="outer")
    if len(joined) != 1256 or not joined["_merge"].eq("both").all():
        raise ValueError("Source segmentation and metrics contain different trial identities")
    for e in ("Onset", "Offset"):
        x = joined[f"{e}_s_metrics"].to_numpy(float)
        y = joined[f"{e}_s_reviewed"].to_numpy(float)
        if not np.allclose(x, y, atol=1e-6, rtol=0):
            raise ValueError(f"{e} times in metric and reviewed boundary files disagree")
    corrections = {
        ("subject11", "Triceps 330 ms", 9): (3.467, 4.133),
        ("subject8", "Biceps 330 ms", 4): (3.300, 4.417),
        ("subject5", "Biceps 330 ms", 6): (1.983, 3.083),
    }
    for (subject, cond, trial), target in corrections.items():
        part = joined.loc[(joined.Subject == subject) & (joined.Condition == cond) & (joined.Trial == trial)]
        if len(part) != 1 or not np.allclose(
            part[["Onset_s_metrics", "Offset_s_metrics"]].iloc[0].to_numpy(float),
            target, atol=0.002, rtol=0):
            raise ValueError(f"Reviewed correction absent: {subject} / {cond} / {trial}")

    tri = all_trials.loc[all_trials.Condition.isin(CONDITIONS)].copy()
    counts = tri.groupby("Condition").size().to_dict()
    if counts != EXPECTED_COUNTS or len(tri) != 717 or tri.Subject.nunique() != 9:
        raise ValueError(f"Experiment 1 Triceps cohort mismatch: {counts}; "
                         f"trials={len(tri)}, participants={tri.Subject.nunique()}")
    if tri.groupby("Subject").Condition.nunique().ne(4).any():
        raise ValueError("Not all nine Triceps participants have four conditions")
    if not np.isfinite(tri[[m[0] for m in METRICS]].to_numpy(float)).all():
        raise ValueError("Nonfinite kinematic data for selected metrics")

    block = contrasts.loc[contrasts.analysis_group.eq(GROUP) &
                          contrasts.metric_key.isin([m[0] for m in METRICS])].copy()
    expected_pairs = {frozenset((a, b)) for i, a in enumerate(CONDITIONS)
                      for b in CONDITIONS[i + 1:]}
    for metric, _, _ in METRICS:
        g = block.loc[block.metric_key.eq(metric)]
        pairs = [frozenset((a, b)) for a, b in zip(g.condition_A, g.condition_B)]
        if len(g) != 6 or set(pairs) != expected_pairs or len(set(pairs)) != 6:
            raise ValueError(f"Missing or duplicate planned contrasts for {metric}")
        if not g.model_order_adjusted.astype(str).str.lower().eq("true").all():
            raise ValueError(f"Some {metric} planned contrasts were not order-adjusted")
        if not np.isfinite(g[["p_raw", "p_adj", "estimate_A_minus_B"]].to_numpy(float)).all():
            raise ValueError(f"Nonfinite contrast statistics for {metric}")
        if not np.all((g.p_raw >= 0) & (g.p_raw <= 1) & (g.p_adj >= 0) & (g.p_adj <= 1)):
            raise ValueError(f"Invalid p-values for {metric}")

    return tri, block, paths, meta


def fmt_p(p):
    return "< 0.0001" if p < 0.0001 else f"= {p:.4f}"


def selected_comparisons(group, metric, mode):
    g = group.loc[group.metric_key.eq(metric)].copy()
    if mode == "none":
        return g.iloc[0:0]
    if mode == "focus":
        desired = frozenset(("Triceps 100 ms", "Triceps 330 ms"))
        g = g.loc[g.apply(lambda r: frozenset((r.condition_A, r.condition_B)) == desired, axis=1)]
    elif mode == "fdr":
        g = g.loc[g.p_adj < .05]
    elif mode == "nominal":
        g = g.loc[g.p_raw < .05]
    pos = {c: i for i, c in enumerate(CONDITIONS)}
    g = g.copy()
    g["span"] = (g.condition_A.map(pos) - g.condition_B.map(pos)).abs()
    return g.sort_values(["span", "p_adj", "p_raw"])


def plot_panel(fig, ax_top, ax_bottom, index, trials, contrasts, metric, title, ylabel,
               bracket_mode, font_scale):
    xs = np.arange(4, dtype=float)
    d = trials[["Subject", "Condition", metric]].copy()
    subject_means = d.groupby(["Subject", "Condition"])[metric].mean().unstack().reindex(columns=CONDITIONS)
    if subject_means.isna().any().any() or len(subject_means) != 9:
        raise ValueError(f"Incomplete participant means: {metric}")
    means = subject_means.mean(axis=0)
    sds = subject_means.std(axis=0, ddof=1)
    values = [d.loc[d.Condition.eq(cond), metric].to_numpy(float) for cond in CONDITIONS]

    violins = ax_top.violinplot(values, positions=xs, widths=.78,
                                showmeans=False, showmedians=False, showextrema=False)
    for obj, color in zip(violins["bodies"], COLORS):
        obj.set_facecolor(color)
        obj.set_alpha(.92)
        obj.set_edgecolor("#626262")
        obj.set_linewidth(1.10)
    ax_top.boxplot(values, positions=xs, widths=.19, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "white", "edgecolor": "#393939", "alpha": .80, "linewidth": 1.2},
                   whiskerprops={"color": "#393939", "linewidth": 1.0},
                   capprops={"color": "#393939", "linewidth": 1.0},
                   medianprops={"color": "#242424", "linewidth": 1.25})
    rng = np.random.default_rng(20261020 + index)
    for x, arr in zip(xs, values):
        jitter = np.clip(rng.normal(0, .042, len(arr)), -.105, .105)
        ax_top.scatter(x + jitter, arr, s=16 * font_scale, color="#515151", alpha=.49,
                       linewidths=0, zorder=2, rasterized=True)
    for x, y in zip(xs, means):
        ax_top.scatter(x, y, s=93 * font_scale, color="#E32726", zorder=8,
                       edgecolors="white", linewidths=1.15)

    tick_labels = [f"{c.split()[-2]} {c.split()[-1]}\n{means[c]:.2f} ± {sds[c]:.2f}"
                   for c in CONDITIONS]
    ax_top.set_xticks(xs, labels=tick_labels)
    ax_top.set_xlim(-.52, 3.52)
    ax_top.tick_params(axis="x", labelsize=14.5 * font_scale, pad=8, length=0)
    ax_top.tick_params(axis="y", labelsize=14.5 * font_scale)
    ax_top.set_ylabel(ylabel, fontsize=17.5 * font_scale, labelpad=9)

    comparisons = selected_comparisons(contrasts, metric, bracket_mode)
    lo = float(min(map(np.min, values)))
    hi = float(max(map(np.max, values)))
    spread = max(hi - lo, abs(hi) * .14, .12 if "duration" in metric else 0.1)
    # Enough annotation area while preserving large actual data region.
    extra = (.21 + .16 * len(comparisons)) * spread if len(comparisons) else .10 * spread
    ax_top.set_ylim(lo - .055 * spread, hi + extra)
    positions = {c: i for i, c in enumerate(CONDITIONS)}
    for n, cmp in enumerate(comparisons.itertuples(index=False)):
        left, right = sorted((positions[cmp.condition_A], positions[cmp.condition_B]))
        y = hi + (.10 + .18 * n) * spread
        h = .018 * spread
        significant = float(cmp.p_adj) < .05
        # Dashed gray for raw-significant but FDR-nonsignificant findings.
        line_color, line_style = ("#222222", "-") if significant else ("#555555", "--")
        ax_top.plot([left, left, right, right], [y, y+h, y+h, y],
                    color=line_color, linestyle=line_style, linewidth=1.20, clip_on=False)
        label = f"P {fmt_p(float(cmp.p_raw))}   |   $P_{{\\mathrm{{adj}}}}$ {fmt_p(float(cmp.p_adj))}"
        ax_top.text((left + right)/2, y+h+.015*spread, label,
                    ha="center", va="bottom", fontsize=14.2 * font_scale,
                    fontweight="normal", clip_on=False,
                    bbox={"facecolor": "white", "alpha": .76, "edgecolor": "none", "pad": 1.7})

    ax_top.grid(axis="y", alpha=.14, linewidth=.7)
    ax_top.set_axisbelow(True)
    for spine in ax_top.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color("#333333")

    # Individual participant trajectories, same axis tick size as the upper row.
    for _, row in subject_means.iterrows():
        ys = row.to_numpy(float)
        ax_bottom.plot(xs, ys, color="#AAAAB0", linewidth=1.15 * font_scale,
                       alpha=.85, zorder=1)
        for x, y, color in zip(xs, ys, COLORS):
            ax_bottom.scatter(x, y, s=33 * font_scale, color=color,
                              edgecolors="white", linewidths=.55, zorder=2)
    ax_bottom.set_xlim(-.52, 3.52)
    ax_bottom.set_xticks(xs, labels=[c.split()[-2] + " " + c.split()[-1] for c in CONDITIONS])
    ax_bottom.tick_params(axis="x", labelsize=14.5 * font_scale, pad=4, length=0)
    ax_bottom.tick_params(axis="y", labelsize=14.5 * font_scale)
    ax_bottom.set_title("Individual subjects", fontsize=16.2 * font_scale, pad=8)
    ax_bottom.grid(axis="y", alpha=.15, linewidth=.7)
    ax_bottom.set_axisbelow(True)
    for side in ("top", "right"):
        ax_bottom.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax_bottom.spines[side].set_linewidth(1.0)
        ax_bottom.spines[side].set_color("#444444")


def draw(trials, contrasts, output_dir, bracket_mode, dpi, preview):
    output_dir.mkdir(parents=True, exist_ok=False)
    output = output_dir / "Fig3_Triceps_Experiment2.tiff"
    # Consistent with latest enlarged Biceps figure: 24.5in width x 12.5in height.
    w, h = 24.5, 12.5
    font_scale = w / 22.2
    with mpl.rc_context({"font.family": "DejaVu Sans", "axes.linewidth": .95,
                         "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(w, h), facecolor="white")
        left, right, gutter = .065, .985, .070
        pane_w = ((right-left) - 2*gutter)/3
        for i, (metric, title, ylabel) in enumerate(METRICS):
            x = left + i*(pane_w + gutter)
            upper = fig.add_axes((x, .475, pane_w, .420))
            lower = fig.add_axes((x, .070, pane_w, .282))
            plot_panel(fig, upper, lower, i, trials, contrasts, metric, title, ylabel,
                       bracket_mode, font_scale)
            fig.text(x, .981, f"({chr(ord('a')+i)})  {title}",
                     ha="left", va="top", fontsize=22.5 * font_scale,
                     fontweight="bold")
        fig.savefig(output, dpi=dpi, format="tiff", facecolor="white",
                    pil_kwargs={"compression": "tiff_lzw"})
        if preview:
            fig.savefig(output.with_suffix(".png"), dpi=180, facecolor="white")
        plt.close(fig)
    return output


def main():
    args = args_parser()
    if not (150 <= args.dpi <= 1200):
        raise ValueError("--dpi must be between 150 and 1200")
    run = (args.run_dir or args.root/RUN_REL).expanduser().resolve()
    trials, contrasts, paths, qc = read_verified_inputs(run, args.root)
    print(f"[SOURCE] {run}")
    print(f"[EXPERIMENT 1 TRICEPS] {len(trials)} trials; {trials.Subject.nunique()} participants")
    for metric, title, _ in METRICS:
        rows = selected_comparisons(contrasts, metric, args.brackets)
        for r in rows.itertuples():
            print(f"[BRACKET] {title}: {r.condition_A} vs {r.condition_B} | "
                  f"P={r.p_raw:.6g}; P_adj={r.p_adj:.6g}; "
                  f"FDR={'significant' if r.p_adj < .05 else 'not significant'}")
    if args.verify_only:
        print("[VERIFIED] Source identities, boundary audit, 3 metrics, planned contrasts. No outputs created.")
        print("[QC] WARNING: Reviewed input remains QC pending; no final inference authorized.")
        return
    dest = (args.output_dir if args.output_dir else args.root/"generated_results"/
            f"Fig3_Triceps_Experiment2_{datetime.now():%Y%m%d_%H%M%S}").expanduser().resolve()
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {dest}")
    figure = draw(trials, contrasts, dest, args.brackets, args.dpi, args.preview_png)
    audit = {
        "source_run": str(run),
        "source_hashes": {k: sha256(p) for k, p in paths.items()},
        "qc_classification": qc["classification"],
        "source_experiment": 1,
        "manuscript_experiment": 2,
        "analysis_group": GROUP,
        "trials": len(trials),
        "participants": trials.Subject.nunique(),
        "condition_trial_counts": EXPECTED_COUNTS,
        "metrics": [m[0] for m in METRICS],
        "bracket_policy": args.brackets,
        "p_values": "Read-only order-adjusted LMM; BH-FDR within outcome/experiment",
        "warning": "QC pending; figure does not constitute fully validated manuscript inference",
    }
    (dest/"Figure3_Data_Audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[TIFF] {figure}")
    if args.preview_png:
        print(f"[PNG] {figure.with_suffix('.png')}")
    print("[QC WARNING] The underlying analysis remains classified as exploratory/QC pending.")


if __name__ == "__main__":
    main()
