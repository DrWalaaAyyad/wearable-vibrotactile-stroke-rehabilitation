"""Publication-quality ENLARGED BICEPS figures using the REVIEWED Oct 13, 2026 analysis.

Creates two BICEPS figures (no LOSO input is needed):
    Fig2_Biceps_Experiment1.tiff
        Peak speed, Peak-to-end duration, Total movement duration
    Fig4_Biceps_Experiment3.tiff
        Baseline plus all Biceps timing conditions for Peak speed,
        Peak-to-end duration, Total movement duration, Minimum acceleration

Each metric has a violin/box/trial plot (top) and paired-subject plot (bottom).
Statistics are read ONLY from Data/3_Statistical_Analysis_Code/Reviewed_Run by default.
No statistical model is refitted. No original figure or CSV is overwritten.
Figures save to a NEW timestamped generated_results/Biceps_Figures_* folder.
P-value annotations show raw P and FDR-adjusted P_adj only. Participant
support and LOSO annotations have been removed from the figures.
The original mixed-model comparisons are NOT recalculated or overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Default root is the repository root.
from figure_inputs import ROOT as DEFAULT_ROOT, RUN_REL, read_boundaries, boundary_path
REVIEWED_RUN_NAME = "Reviewed_Run"
REVIEWED_QC_METADATA = "00_REVIEWED_BOUNDARIES_QC_PENDING.json"

# Manually reviewed forward-reaching windows from Exp 1; TWO are
# Biceps, and all three are checked to ensure the updated run is selected.
REVIEWED_EXP1_WINDOWS = {
    ("subject11", "Triceps 330 ms", 9): (3.467, 4.133),
    ("subject8", "Biceps 330 ms", 4): (3.300, 4.417),
    ("subject5", "Biceps 330 ms", 6): (1.983, 3.083),
}


EXP1_CONDITIONS = ["Biceps 250 ms", "Biceps 330 ms", "Biceps 480 ms"]
EXP1_GROUP = "Exp1_Biceps_9"

COLORS = {
    "Baseline": "#A6A6A6",
    "Biceps 100 ms": "#78ABD8",
    "Biceps 250 ms": "#5FA8D3",
    "Biceps 330 ms": "#315FAE",
    "Biceps 480 ms": "#17336B",
}

# (canonical key, subplot heading, Y label, possible source-column names)
BASE_METRICS = [
    ("peak_speed", "Peak speed", "Peak speed (m/s)", ("peak_speed",)),
    ("peak_end_duration", "Peak-to-end duration", "Peak-to-end duration (s)",
     ("peak_end_duration",)),
    ("total_duration", "Total movement duration", "Movement duration (s)",
     ("total_duration",)),
]
EXP1_METRICS = BASE_METRICS
EXP2_METRICS = BASE_METRICS + [
    ("min_accel", "Minimum acceleration", "Minimum acceleration (m/s²)",
     ("min_accel", "min_acceleration", "minimum_acceleration",
      "minimum_accel", "min_acc", "accel_min")),
]

TRIAL_FILENAME = "01_all_trial_metrics_15.csv"
EXP1_CONTRAST_FILENAME = "23_order_contrasts.csv"
REQUIRED_STATS = {
    "metric_key", "analysis_group", "condition_A", "condition_B",
    "estimate_A_minus_B", "p_raw", "p_adj",
}


@dataclass(frozen=True)
class Metric:
    trial_key: str
    stats_key: str
    title: str
    ylabel: str


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                   help="Repository root")
    p.add_argument("--run-dir", type=Path,
                   help="Reviewed_Run directory containing both source experiment folders")
    p.add_argument("--output-dir", type=Path,
                   help="Where to save TIFFs (default: generated_results/Biceps_Figures)")
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--brackets", choices=("nominal", "fdr", "all"),
                   default="nominal", help="Which comparison brackets to display")
    p.add_argument("--preview-png", action="store_true",
                   help="Save additional lightweight PNG previews")
    p.add_argument("--verify-only", action="store_true",
                   help="Validate selected run/metrics/contrasts without drawing figures")
    p.add_argument("--exp2-group", type=str,
                   help="Exact Experiment 2 Biceps analysis_group, if auto-detection is ambiguous")
    p.add_argument("--exp2-conditions", nargs="+", type=str,
                   help='Override Exp 2 conditions (include "Baseline", e.g. "Baseline" "Biceps 100 ms" "Biceps 330 ms")')
    return p.parse_args()


def exp1_required(folder):
    return [folder / TRIAL_FILENAME,
            folder / EXP1_CONTRAST_FILENAME]


def find_stats_file(folder: Path, exp: int) -> Path:
    """Select an existing statistics CSV, not a re-estimated model.

    Exp 1 always uses the original order-adjusted file. Exp 2 prefers the
    same filename, but can find a different contrasts CSV in its own folder.
    """
    if exp == 1:
        path = folder / EXP1_CONTRAST_FILENAME
        if not path.is_file():
            raise FileNotFoundError(f"Missing Experiment 1 contrasts: {path}")
        return path

    preferred = (
        "23_order_contrasts.csv", "23_contrasts.csv",
        "22_order_contrasts.csv", "22_contrasts.csv",
        "21_planned_contrasts.csv", "20_planned_contrasts.csv",
        "planned_contrasts.csv", "contrasts.csv",
    )
    candidates = [folder / name for name in preferred]
    candidates += sorted(folder.glob("*contrast*.csv"))
    checked = set()
    for path in candidates:
        if path in checked or not path.is_file():
            continue
        checked.add(path)
        try:
            cols = set(pd.read_csv(path, nrows=0).columns)
        except (OSError, ValueError, pd.errors.ParserError):
            continue
        if REQUIRED_STATS <= cols:
            return path
    raise FileNotFoundError(
        f"Cannot find Experiment 2 planned-contrasts CSV with columns "
        f"{sorted(REQUIRED_STATS)} under {folder}. Available CSVs: "
        f"{[p.name for p in folder.glob('*.csv')]}"
    )


def validate_run(run: Path, root: Path):
    if not (run / REVIEWED_QC_METADATA).is_file():
        return False
    if not all(p.is_file() for p in exp1_required(run / "Experiment_1")):
        return False
    exp2 = run / "Experiment_2"
    if not (exp2 / TRIAL_FILENAME).is_file():
        return False
    if not all(boundary_path(root, exp).is_file()
               for exp in (1, 2)):
        return False
    try:
        find_stats_file(exp2, 2)
    except FileNotFoundError:
        return False
    return True


def find_run(root: Path, override: Path | None):
    # Do NOT silently choose a newer or older result directory.
    # The exact run can be changed explicitly using --run-dir.
    run = (override if override is not None else
           root / RUN_REL).expanduser().resolve()
    if not validate_run(run, root):
        raise FileNotFoundError(
            f"Cannot verify the reviewed analysis run at: {run}\n"
            "Expected the reviewed-run QC metadata, both experiments' "
            "trial metrics/boundary audit CSVs, order contrasts, "
            "and saved order-adjusted contrasts.\n"
            "Use --run-dir PATH to explicitly select a DIFFERENT reviewed run."
        )
    return run


def verify_reviewed_run(run: Path, root: Path):
    """Fail closed if inputs are stale or different from reviewed segmentation."""
    meta_path = run / REVIEWED_QC_METADATA
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("classification") != "EXPLORATORY_QC_PENDING_NOT_FINAL_VALIDATED":
        raise ValueError("Reviewed run QC classification missing or unexpected")
    sources = metadata.get("segmentation_sources", [])
    source_counts = {int(r.get("experiment", -1)): int(r.get("changed_boundaries", -1))
                     for r in sources}
    if source_counts != {1: 3, 2: 0}:
        raise ValueError(f"Reviewed segmentation changes do not match 3 Exp1 / 0 Exp2: {source_counts}")

    for exp, expected_count in ((1, 1256), (2, 900)):
        folder = run / f"Experiment_{exp}"
        boundary = read_boundaries(root, exp)
        trials = pd.read_csv(folder / TRIAL_FILENAME, low_memory=False)
        for name, data, id_col in (("Boundaries", boundary, "Analysis_trial"),
                                   ("Metrics", trials, "Trial")):
            require_columns(data, ("Subject", "Condition", id_col), f"Exp{exp} {name}")
            if len(data) != expected_count:
                raise ValueError(f"Exp{exp}: expected {expected_count} rows of {name}, got {len(data)}")
            if data.duplicated(["Subject", "Condition", id_col]).any():
                raise ValueError(f"Exp{exp}: duplicate {name} identities")
        require_columns(boundary, ("Onset_s", "Offset_s"), f"Exp{exp} boundaries")
        for old_name, new_name in (("Onset_s", "Onset_s"), ("Offset_s", "Offset_s")):
            if new_name not in trials.columns:
                raise ValueError(f"Exp{exp}: metrics lack {new_name} source boundary")
        matched = boundary[["Subject", "Condition", "Analysis_trial", "Onset_s", "Offset_s"]].merge(
            trials[["Subject", "Condition", "Trial", "Onset_s", "Offset_s"]],
            left_on=["Subject", "Condition", "Analysis_trial"],
            right_on=["Subject", "Condition", "Trial"], how="outer",
            suffixes=("_boundary", "_metrics"), indicator=True,
            validate="one_to_one")
        if not matched["_merge"].eq("both").all():
            raise ValueError(f"Exp{exp}: boundary and metric trial identities differ")
        for side in ("Onset", "Offset"):
            if not np.allclose(matched[f"{side}_s_boundary"].to_numpy(float),
                               matched[f"{side}_s_metrics"].to_numpy(float),
                               atol=1e-6, rtol=0):
                raise ValueError(f"Exp{exp}: {side} used for metrics differs from reviewed boundaries")
        if exp == 1:
            for (subject, cond, trial), (onset, offset) in REVIEWED_EXP1_WINDOWS.items():
                row = boundary.loc[
                    boundary.Subject.astype(str).eq(subject) &
                    boundary.Condition.astype(str).eq(cond) &
                    boundary.Analysis_trial.eq(trial)]
                if len(row) != 1 or not np.allclose(
                        row[["Onset_s", "Offset_s"]].iloc[0].to_numpy(float),
                        [onset, offset], atol=0.002, rtol=0):
                    raise ValueError(f"Missing reviewed Exp1 movement window: {(subject, cond, trial)}")
    print("[VERIFIED] Reviewed Exp1 boundaries (3 corrections), Exp2 unchanged (metadata)")
    print("[QC] Pending: these are EXPLORATORY results, not fully validated manuscript inference")



def require_columns(data: pd.DataFrame, names, label):
    missing = set(names) - set(data.columns)
    if missing:
        raise ValueError(f"{label} missing columns: {sorted(missing)}")


def read_experiment(run: Path, exp: int):
    folder = run / f"Experiment_{exp}"
    trials_path = folder / TRIAL_FILENAME
    stats_path = find_stats_file(folder, exp)
    trials = pd.read_csv(trials_path, low_memory=False)
    contrasts = pd.read_csv(stats_path, low_memory=False)
    require_columns(trials, ("Subject", "Condition"), str(trials_path))
    require_columns(contrasts, REQUIRED_STATS, str(stats_path))
    trials["Condition"] = trials["Condition"].astype(str).str.strip()
    contrasts["condition_A"] = contrasts["condition_A"].astype(str).str.strip()
    contrasts["condition_B"] = contrasts["condition_B"].astype(str).str.strip()
    contrasts["analysis_group"] = contrasts["analysis_group"].astype(str).str.strip()
    for pcol in ("p_raw", "p_adj", "estimate_A_minus_B"):
        contrasts[pcol] = pd.to_numeric(contrasts[pcol], errors="coerce")

    if exp == 1:
        require_columns(contrasts, ("model_order_adjusted",), str(stats_path))
        # Verify only the Biceps rows being shown; unrelated rows do not matter.
        bi = contrasts.loc[contrasts["analysis_group"].eq(EXP1_GROUP)]
        if bi.empty or not bi["model_order_adjusted"].astype(str).str.lower().eq("true").all():
            raise ValueError(
                "Experiment 1 Biceps contrasts are not all order-adjusted "
                f"or group '{EXP1_GROUP}' is missing in {stats_path}."
            )
        loso = None
        print(f"[EXP 1] Planned contrasts: {stats_path.name} (order-adjusted)")
    else:
        loso = None  # LOSO is not used for drawing these figures.
        require_columns(contrasts, ("model_order_adjusted",), str(stats_path))
        if not contrasts["model_order_adjusted"].astype(str).str.lower().eq("true").all():
            raise ValueError("Experiment 2 planned contrasts are not uniformly order-adjusted")
        if "model_order_adjusted" in contrasts.columns:
            yes = contrasts.model_order_adjusted.astype(str).str.lower().eq("true").sum()
            print(f"[EXP 2] Planned contrasts: {stats_path.name} "
                  f"({yes}/{len(contrasts)} rows marked order-adjusted)")
        else:
            print(f"[EXP 2] Planned contrasts: {stats_path.name} "
                  "(order-adjustment metadata unavailable)")
        print("[EXP 2] No LOSO annotations")
    return trials, contrasts, loso


def make_metric_configs(trials, contrasts, desired):
    configs = []
    stat_keys = set(contrasts["metric_key"].astype(str))
    for canonical, title, ylabel, aliases in desired:
        trial_key = next((k for k in aliases if k in trials.columns), None)
        stats_key = next((k for k in aliases if k in stat_keys), None)
        if trial_key is None or stats_key is None:
            raise ValueError(
                f"Cannot plot {title} ({canonical}). Trial column: {trial_key}; "
                f"contrasts metric_key: {stats_key}. Tried aliases {aliases}. "
                f"Trial columns: {list(trials.columns)}; "
                f"statistics metric keys: {sorted(stat_keys)}"
            )
        configs.append(Metric(trial_key, stats_key, title, ylabel))
    return configs


def exp2_conditions(trials, override):
    if override:
        wanted = list(override)
    else:
        # Display Baseline first, followed by all timed Biceps conditions.
        # Do not add Biceps or co-stimulation conditions.
        pattern = re.compile(r"^Biceps\s+(\d+)\s*ms$", flags=re.I)
        found = []
        for s in trials["Condition"].dropna().unique():
            m = pattern.fullmatch(str(s).strip())
            if m:
                found.append((int(m.group(1)), str(s).strip()))
        baseline_names = [str(s).strip() for s in trials["Condition"].dropna().unique()
                          if str(s).strip().lower() == "baseline"]
        if len(baseline_names) != 1:
            raise ValueError(
                "Experiment 2 requires a Baseline condition; found "
                f"{baseline_names}. Available conditions: "
                f"{sorted(trials['Condition'].unique())}"
            )
        wanted = baseline_names + [s for _, s in sorted(found)]
    if len(wanted) < 3 or not any(str(c).lower() == "baseline" for c in wanted):
        raise ValueError(
            "Experiment 2 must include Baseline and at least 2 Biceps timing conditions; "
            f"found {wanted}. Available conditions: "
            f"{sorted(trials['Condition'].unique())}. "
            "Use --exp2-conditions to specify exact Biceps condition labels."
        )
    missing = set(wanted) - set(trials["Condition"])
    if missing:
        raise ValueError(f"Experiment 2 conditions not in trial data: {sorted(missing)}")
    if len(wanted) != len(set(wanted)):
        raise ValueError(f"Duplicate Experiment 2 conditions: {wanted}")
    return wanted


def resolve_exp2_group(contrasts, conditions, override=None):
    if override:
        if override not in set(contrasts["analysis_group"]):
            raise ValueError(f"--exp2-group {override!r} not in "
                             f"{sorted(contrasts['analysis_group'].unique())}")
        return override
    c = contrasts.loc[contrasts.condition_A.isin(conditions) &
                      contrasts.condition_B.isin(conditions)].copy()
    groups = c["analysis_group"].dropna().unique().tolist()
    preferred = [g for g in groups if "biceps" in g.lower() and
                 re.search(r"exp(?:eriment)?[_ -]?2", g, flags=re.I)]
    if len(preferred) == 1:
        return preferred[0]
    # Experiment 2 may use a combined analysis-group label (e.g.
    # Exp2_All_9), even when the rows compare Baseline and Biceps conditions.
    # The group is safe to choose if it is the ONLY group with contrasts
    # restricted to the requested Biceps conditions. Completeness is
    # checked for every metric by contrasts_for() before plotting.
    if len(groups) == 1:
        return groups[0]
    raise ValueError(
        f"Cannot uniquely identify Experiment 2 Biceps analysis_group: "
        f"{groups}. Set --exp2-group to the correct name."
    )


def contrasts_for(group, metric, conditions, contrasts):
    c = contrasts.loc[
        contrasts["metric_key"].astype(str).eq(metric) &
        contrasts["analysis_group"].eq(group) &
        contrasts["condition_A"].isin(conditions) &
        contrasts["condition_B"].isin(conditions)
    ].copy()
    expected = {frozenset((a, b))
                for i, a in enumerate(conditions) for b in conditions[i + 1:]}
    actual = [frozenset((r.condition_A, r.condition_B)) for r in c.itertuples()]
    if set(actual) != expected or len(actual) != len(expected):
        missing = [sorted(x) for x in expected - set(actual)]
        raise ValueError(
            f"Incomplete/duplicate planned contrasts: {group} | {metric}; "
            f"expected {len(expected)} pairs, got {len(actual)} rows. "
            f"Missing pairs: {missing}."
        )
    if c[["p_raw", "p_adj", "estimate_A_minus_B"]].isna().any().any():
        raise ValueError(f"Missing p-value or estimate for {group} / {metric}")
    return c




def subject_summary(trials, metric, conditions):
    d = trials.loc[trials["Condition"].isin(conditions),
                   ["Subject", "Condition", metric]].copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    d = d.dropna(subset=[metric])
    means = d.groupby(["Subject", "Condition"])[metric].mean().unstack()
    means = means.reindex(columns=conditions)
    missing = [c for c in conditions if d[d.Condition.eq(c)].empty]
    if missing:
        raise ValueError(f"No valid observations for {metric} under {missing}")
    return d, means, means.mean(axis=0), means.std(axis=0, ddof=1)




def fmt_p(p):
    return "<0.0001" if p < 0.0001 else f"={p:.4f}"


def short_label(condition):
    parts = condition.split()
    return " ".join(parts[-2:]) if len(parts) >= 2 else condition


def condition_colors(conditions):
    fallback = plt.colormaps["Oranges"](np.linspace(0.35, 0.8, len(conditions)))
    return [COLORS.get(c, fallback[i]) for i, c in enumerate(conditions)]


def plot_one(ax_top, ax_bottom, trials, group, conditions, metric,
             contrasts, loso, mode, fontsize_scale=1.0):
    sub, sm, mean, sd = subject_summary(trials, metric.trial_key, conditions)
    x = np.arange(len(conditions), dtype=float)
    colors = condition_colors(conditions)
    values = [sub.loc[sub.Condition.eq(c), metric.trial_key].to_numpy(float)
              for c in conditions]

    violin = ax_top.violinplot(values, positions=x, widths=0.78,
                               showmeans=False, showmedians=False,
                               showextrema=False)
    for part, color in zip(violin["bodies"], colors):
        part.set_facecolor(color)
        part.set_alpha(0.88)
        part.set_edgecolor("#666666")
        part.set_linewidth(1.2)
    ax_top.boxplot(values, positions=x, widths=0.20, showfliers=False,
                   patch_artist=True,
                   boxprops={"facecolor": "white", "edgecolor": "black",
                             "linewidth": 1.35, "alpha": 0.78},
                   medianprops={"color": "black", "linewidth": 1.45},
                   whiskerprops={"color": "black", "linewidth": 1.1},
                   capprops={"color": "black", "linewidth": 1.1})

    rng = np.random.default_rng(20261013)
    for xx, v in zip(x, values):
        jitter = np.clip(rng.normal(0, 0.045, size=len(v)), -0.11, 0.11)
        ax_top.scatter(xx + jitter, v, s=18, c="#4F4F4F", alpha=0.56,
                       zorder=2, edgecolors="none", rasterized=True)
    for xx, m in zip(x, mean):
        ax_top.scatter(xx, m, color="#E31A1C", edgecolors="white",
                       linewidths=1.2, s=96, zorder=8)

    ax_top.set_ylabel(metric.ylabel, fontsize=18 * fontsize_scale, labelpad=6)
    # Consistent label-to-own-axis spacing for every metric panel.
    ax_top.yaxis.set_label_coords(-0.105, 0.5)
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(
        [f"{short_label(c)}\n{mean[c]:.2f} ± {sd[c]:.2f}" for c in conditions],
        fontsize=15 * fontsize_scale)
    ax_top.tick_params(axis="x", length=0, pad=9)
    ax_top.tick_params(axis="y", labelsize=14.5 * fontsize_scale)

    cdf = contrasts_for(group, metric.stats_key, conditions, contrasts)
    if mode == "nominal":
        selected = cdf.loc[cdf.p_raw < 0.05].copy()
    elif mode == "fdr":
        selected = cdf.loc[cdf.p_adj < 0.05].copy()
    else:
        selected = cdf.copy()
    pos = {c: i for i, c in enumerate(conditions)}
    selected["_span"] = (selected.condition_A.map(pos) -
                         selected.condition_B.map(pos)).abs()
    selected = selected.sort_values(["_span", "p_adj", "p_raw"])

    ys = np.concatenate(values)
    data_min, data_max = float(np.min(ys)), float(np.max(ys))
    span = max(data_max - data_min, abs(data_max) * 0.14, 0.1)
    extra = (0.16 + 0.22 * len(selected)) * span if len(selected) else 0.16 * span
    ax_top.set_ylim(data_min - 0.05 * span, data_max + extra)

    for i, cr in enumerate(selected.itertuples()):
        a, b = cr.condition_A, cr.condition_B
        left, right = sorted((pos[a], pos[b]))
        y = data_max + (0.08 + 0.22 * i) * span
        h = 0.026 * span
        ax_top.plot([left, left, right, right], [y, y + h, y + h, y],
                    color="black", linewidth=1.1, clip_on=False)
        label = f"P{fmt_p(cr.p_raw)}   |   P$_{{adj}}${fmt_p(cr.p_adj)}"
        ax_top.text((left + right) / 2, y + h + 0.016 * span,
                    label, ha="center", va="bottom",
                    fontsize=14.5 * fontsize_scale, fontweight="normal", linespacing=1.0,
                    clip_on=False,
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white",
                          "edgecolor": "none", "alpha": 0.72})
    ax_top.set_axisbelow(True)
    ax_top.grid(axis="y", alpha=0.16, lw=0.7)

    for _, series in sm.iterrows():
        arr = series.to_numpy(dtype=float)
        ax_bottom.plot(x, arr, color="#A9A9A9", lw=1.25,
                       alpha=0.82, zorder=1)
        for xx, v, color in zip(x, arr, colors):
            if np.isfinite(v):
                ax_bottom.scatter(xx, v, s=36, c=[color],
                                  edgecolors="white", linewidths=0.5,
                                  zorder=2)
    ax_bottom.set_xlim(-0.55, len(x) - 0.45)
    ax_top.set_xlim(-0.55, len(x) - 0.45)
    ax_bottom.set_title("Individual subjects", fontsize=16.2 * fontsize_scale,
                        pad=8)
    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels([short_label(c) for c in conditions],
                              fontsize=15 * fontsize_scale)
    ax_bottom.tick_params(axis="y", labelsize=14.5 * fontsize_scale)
    ax_bottom.grid(axis="y", alpha=0.16, lw=0.7)
    for side in ("top", "right", "left", "bottom"):
        ax_top.spines[side].set_visible(True)
        ax_top.spines[side].set_linewidth(1.1)
    ax_bottom.spines["top"].set_visible(False)
    ax_bottom.spines["right"].set_visible(False)
    ax_bottom.spines["left"].set_linewidth(1.0)
    ax_bottom.spines["bottom"].set_linewidth(1.0)


def make_figure(trials, contrasts, loso, group, conditions,
                metrics, output_path, dpi=600, mode="nominal", preview=False):
    # Preflight all metrics before writing any figure.
    for metric in metrics:
        subject_summary(trials, metric.trial_key, conditions)
        contrasts_for(group, metric.stats_key, conditions, contrasts)

    ncols = len(metrics)
    # Keep each metric panel about the same physical size as the source figure.
    # Manuscript-width figure: expand the whole canvas while scaling the text.
    # Merely increasing figsize would make fonts *look smaller* after Word
    # rescales the image to a fixed physical page width.
    previous_width = 22.2 if ncols == 3 else 29.4
    figure_width = 24.5 if ncols == 3 else 33.0
    figure_height = 12.5
    font_scale = figure_width / previous_width
    with mpl.rc_context({"font.family": "DejaVu Sans",
                         "axes.linewidth": 0.9,
                         "pdf.fonttype": 42,
                         "savefig.bbox": "standard"}):
        fig = plt.figure(figsize=(figure_width, figure_height), facecolor="white")
        # Identical figure-space rectangles preserve upper/lower x alignment.
        left_margin, right_margin = 0.065, 0.985
        # Wider gutters clearly associate y-axis titles with their own panels.
        column_gap = 0.070 if ncols == 3 else 0.065
        col_width = ((right_margin - left_margin) - (ncols - 1) * column_gap) / ncols
        top_y, top_height = 0.480, 0.415
        lower_y, lower_height = 0.070, 0.285
        title_y = 0.982
        observed = trials.loc[trials.Condition.isin(conditions)]
        n_subjects, n_trials = observed.Subject.nunique(), len(observed)
        for idx, metric in enumerate(metrics):
            left = left_margin + idx * (col_width + column_gap)
            ax_top = fig.add_axes((left, top_y, col_width, top_height))
            ax_bottom = fig.add_axes((left, lower_y, col_width, lower_height))
            plot_one(ax_top, ax_bottom, trials, group, conditions, metric,
                     contrasts, loso, mode, fontsize_scale=font_scale)
            fig.text(left, title_y, f"({chr(97 + idx)})  {metric.title}",
                     ha="left", va="top", fontsize=22.5 * font_scale, fontweight="bold")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            plt.close(fig)
            raise FileExistsError(f"Output already exists: {output_path}. Use --output-dir to protect prior figures.")
        fig.savefig(output_path, dpi=dpi, format="tiff",
                    facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
        if preview:
            try:
                fig.savefig(output_path.with_suffix(".png"), dpi=200,
                            facecolor="white")
            except OSError as exc:
                print(f"[WARNING] TIFF saved, but PNG preview failed: {exc}")
        plt.close(fig)
    print(f"[TIFF] {output_path} ({dpi} dpi)")






def main():
    args = parse_args()
    if not 150 <= args.dpi <= 1200:
        raise ValueError("--dpi must be between 150 and 1200")
    run = find_run(args.root, args.run_dir)
    verify_reviewed_run(run, args.root)
    out = (args.output_dir if args.output_dir else
           args.root / "generated_results" / ("Biceps_Figures_" +
                                    datetime.now().strftime("%Y%m%d_%H%M%S")))
    print("[SOURCE]", run)

    exp1_trials, exp1_stats, exp1_loso = read_experiment(run, 1)
    exp2_trials, exp2_stats, _ = read_experiment(run, 2)
    cfg1 = make_metric_configs(exp1_trials, exp1_stats, EXP1_METRICS)
    cfg2 = make_metric_configs(exp2_trials, exp2_stats, EXP2_METRICS)
    cats2 = exp2_conditions(exp2_trials, args.exp2_conditions)
    group2 = resolve_exp2_group(exp2_stats, cats2, args.exp2_group)
    # LOSO is not displayed in these figures; no separate Experiment 2 LOSO file needed.
    exp2_loso = None
    print("[EXP 1] Group:", EXP1_GROUP, "| Conditions:", EXP1_CONDITIONS)
    print("[EXP 2] Group:", group2, "| Conditions:", cats2)

    # Preflight both experiments before saving either output.
    for cfg, stats, group, cats in (
        (cfg1, exp1_stats, EXP1_GROUP, EXP1_CONDITIONS),
        (cfg2, exp2_stats, group2, cats2),
    ):
        for metric in cfg:
            contrasts_for(group, metric.stats_key, cats, stats)

    if args.verify_only:
        print("[PREFLIGHT COMPLETE] Both Biceps figures are ready. No files generated.")
        return

    make_figure(exp1_trials, exp1_stats, exp1_loso,
                EXP1_GROUP, EXP1_CONDITIONS, cfg1,
                out / "Fig2_Biceps_Experiment1.tiff", args.dpi,
                args.brackets, args.preview_png)
    make_figure(exp2_trials, exp2_stats, exp2_loso,
                group2, cats2, cfg2,
                out / "Fig4_Biceps_Experiment3.tiff", args.dpi,
                args.brackets, args.preview_png)
    print("[COMPLETE] Exactly 2 enlarged Biceps TIFF figures created. "
          "Only raw and FDR-adjusted P values displayed; no primary model refitted.")


if __name__ == "__main__":
    main()
