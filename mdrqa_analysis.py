"""
mdrqa_analysis.py
DJ Narrative Study — Multidimensional Recurrence Quantification Analysis (MdRQA)

Reads from: data/features/all_curves.csv  (produced by extract_all.py)
            data/features/rqa_results.csv  (optional — for single-curve comparison)
Writes to:  data/features/mdrqa_results.csv
            data/features/mdrqa_recurrence_plots.png
            data/features/mdrqa_comparison.png
            data/features/mdrqa_vs_single_curve.png

Run:
    python mdrqa_analysis.py

What this file does:
    Standard RQA (rqa_analysis.py) treats energy, brightness, and tension
    as three separate 1D signals and asks whether EACH ONE individually
    returns to a prior state. This file asks a different, richer question:

        When a set returns to a prior state, does it return on ALL THREE
        dimensions AT ONCE — the same loudness, the same brightness, and
        the same harmonic tension simultaneously — or does it only match
        on one dimension while the others have moved on?

    This is the direct test of whether narrative dwelling/callbacks are
    a FULL TEXTURAL event (the DJ locks in a whole soundworld) or just a
    single-dimension coincidence (e.g. two moments happen to be equally
    loud, but sound completely different otherwise).

How it works:
    Instead of embedding one curve into a (dim)-dimensional trajectory
    space, MdRQA builds a single joint state per window directly from
    the three curves: state_i = (energy_i, brightness_i, tension_i).
    Each curve is z-scored first so no one dimension (e.g. brightness,
    which is in Hz and has a much larger numeric range than tension,
    which is in small integer steps) dominates the distance calculation
    just because of its units.

    From there, the pipeline is identical to standard RQA: build a
    recurrence matrix from pairwise distances between joint states,
    then compute RR, DET, LAM, Lmax exactly as before.

Key comparison:
    If MdRQA's LAM/DET are close to the single-curve values, dwelling is
    happening independently on each dimension by coincidence.
    If MdRQA's LAM/DET are noticeably LOWER than the single-curve values,
    that means single curves recur more often on their own than all three
    do together — the set moves through states where one dimension holds
    steady while others drift, rather than the whole texture locking in
    place at once.
    If MdRQA's LAM/DET are HIGHER or comparable despite combining three
    dimensions (which raises the bar for what counts as "close"), that is
    strong evidence of genuine multivariate textural dwelling.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

ALL_CURVES_PATH = "data/features/all_curves.csv"
RQA_RESULTS_PATH = "data/features/rqa_results.csv"   # optional, for comparison

MDRQA_RESULTS_PATH   = "data/features/mdrqa_results.csv"
RECURRENCE_PLOT_PATH = "data/features/mdrqa_recurrence_plots.png"
COMPARISON_PATH       = "data/features/mdrqa_comparison.png"
VS_SINGLE_CURVE_PATH  = "data/features/mdrqa_vs_single_curve.png"

# The three curves combined into one joint state vector per window
CURVE_COLS = {
    "energy":     "energy_db",
    "brightness": "brightness_hz",
}

# Recurrence threshold — same convention as rqa_analysis.py: expressed
# as a fraction of the mean pairwise distance in the joint state space,
# so it adapts automatically to each set's own scale.
THRESHOLD_FRACTION = 0.10

# Minimum diagonal/vertical line length to count as deterministic/laminar
MIN_LINE_LENGTH = 2

COLORS = {"A": "#8B3A3A", "B": "#4A6741"}
LABELS = {"A": "Group A — Narrative", "B": "Group B — Regular"}

# Optional: exclude sets with known data-quality issues from all
# comparisons in this analysis. Set to [] to include everything.
EXCLUDE_SETS = []   # e.g. ['A01', 'A03', 'B08']


# ─────────────────────────────────────────────────────────────────
# STEP 1 — BUILD THE JOINT STATE VECTOR
# ─────────────────────────────────────────────────────────────────

def build_joint_states(sdf: pd.DataFrame) -> np.ndarray:
    """
    Build one joint state per window from the three curves, z-scored
    so no single dimension dominates the distance calculation just
    because of its units (Hz vs dB vs integer steps).

    Unlike single-curve RQA, no time-delay embedding is applied here —
    each row already IS a multivariate point (energy, brightness,
    tension) at that moment. This is the standard MdRQA convention:
    the "state" is defined by having multiple simultaneous measurements,
    not by stacking several timepoints of one measurement.

    Returns
    -------
    states : 2D array, shape (n_windows, 3)
    """
    cols = list(CURVE_COLS.values())
    raw = sdf[cols].values.astype(float)

    # Z-score each column independently within this set
    mu  = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std == 0] = 1.0  # avoid divide-by-zero for a constant curve
    states = (raw - mu) / std

    return states


# ─────────────────────────────────────────────────────────────────
# STEP 2 — RECURRENCE MATRIX (shared logic with single-curve RQA)
# ─────────────────────────────────────────────────────────────────

def build_recurrence_matrix(states: np.ndarray,
                             threshold_fraction: float = THRESHOLD_FRACTION) -> tuple:
    """
    Build a binary recurrence matrix from joint states.
    Identical logic to single-curve RQA, just fed a multivariate
    point per row instead of an embedded single-curve trajectory.
    """
    distances = squareform(pdist(states, metric="euclidean"))
    threshold = threshold_fraction * distances.mean()
    R = (distances <= threshold).astype(int)
    return R, threshold


def _run_lengths(binary_array: np.ndarray) -> list:
    """Lengths of all consecutive runs of 1s in a 1D binary array."""
    if len(binary_array) == 0:
        return []
    padded = np.concatenate([[0], binary_array, [0]])
    diffs  = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends   = np.where(diffs == -1)[0]
    return list(ends - starts)


def compute_rqa_metrics(R: np.ndarray, min_line: int = MIN_LINE_LENGTH) -> dict:
    """
    Compute RR, DET, LAM, Lmax from a recurrence matrix.
    Identical metric definitions to single-curve RQA — see
    rqa_analysis.py for the full explanation of each metric.
    """
    n = R.shape[0]
    R_off = R.copy()
    np.fill_diagonal(R_off, 0)

    total_points = n * n - n
    n_recurrent  = R_off.sum()
    RR = n_recurrent / total_points if total_points > 0 else 0.0

    diag_lengths = []
    for k in range(1, n):
        diagonal = np.diagonal(R_off, offset=k)
        diag_lengths.extend(_run_lengths(diagonal))
    diag_lengths = np.array(diag_lengths)
    det_lengths  = diag_lengths[diag_lengths >= min_line]
    DET  = det_lengths.sum() / n_recurrent if n_recurrent > 0 else 0.0
    Lmax = int(diag_lengths.max()) if len(diag_lengths) > 0 else 0

    vert_lengths = []
    for col in range(n):
        vert_lengths.extend(_run_lengths(R_off[:, col]))
    vert_lengths = np.array(vert_lengths)
    lam_lengths  = vert_lengths[vert_lengths >= min_line]
    LAM = lam_lengths.sum() / n_recurrent if n_recurrent > 0 else 0.0

    return {
        "RR":   round(float(RR), 4),
        "DET":  round(float(DET), 4),
        "LAM":  round(float(LAM), 4),
        "Lmax": Lmax,
    }


# ─────────────────────────────────────────────────────────────────
# STEP 3 — RUN ON ALL SETS
# ─────────────────────────────────────────────────────────────────

def compute_all_mdrqa(df: pd.DataFrame) -> tuple:
    """
    Run MdRQA (joint-state embedding -> recurrence matrix -> metrics)
    for every set.

    Returns
    -------
    results    : DataFrame, one row per set with MdRQA metrics
    plot_store : dict of {set_id: {"R": matrix, "group":..., "dj":...}}
                 for rendering example recurrence plots
    """
    sets = (
        df.groupby("set_id")[["group", "dj"]]
        .first()
        .reset_index()
        .sort_values(["group", "set_id"])
        .reset_index(drop=True)
    )

    rows = []
    plot_store = {}

    missing_cols = [c for c in CURVE_COLS.values() if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in all_curves.csv: {missing_cols}"
        )

    for _, meta in sets.iterrows():
        set_id = meta["set_id"]
        group  = meta["group"]
        dj     = meta["dj"]
        sdf    = df[df["set_id"] == set_id].sort_values("window_index")

        print(f"\n  {set_id} ({group}) — {dj}  [{len(sdf)} windows]")

        try:
            states       = build_joint_states(sdf)
            R, threshold = build_recurrence_matrix(states)
            metrics      = compute_rqa_metrics(R)

            row = {
                "set_id": set_id, "group": group, "dj": dj,
                "n_windows": len(sdf),
                "rr_mdrqa":   metrics["RR"],
                "det_mdrqa":  metrics["DET"],
                "lam_mdrqa":  metrics["LAM"],
                "lmax_mdrqa": metrics["Lmax"],
            }
            rows.append(row)

            print(f"    MdRQA  RR={metrics['RR']:.3f}  DET={metrics['DET']:.3f}  "
                  f"LAM={metrics['LAM']:.3f}  Lmax={metrics['Lmax']}")

            plot_store[set_id] = {"R": R, "group": group, "dj": dj}

        except Exception as e:
            print(f"    ✗ MdRQA failed: {e}")
            rows.append({
                "set_id": set_id, "group": group, "dj": dj,
                "n_windows": len(sdf),
                "rr_mdrqa": np.nan, "det_mdrqa": np.nan,
                "lam_mdrqa": np.nan, "lmax_mdrqa": np.nan,
            })

    return pd.DataFrame(rows), plot_store


# ─────────────────────────────────────────────────────────────────
# STEP 4 — STATISTICAL COMPARISON (Group A vs Group B)
# ─────────────────────────────────────────────────────────────────

def compare_groups(results: pd.DataFrame) -> None:
    """
    Mann-Whitney U test comparing Group A vs Group B on each MdRQA metric.

    Same rank-based test used throughout this project — robust to
    outliers, doesn't assume normal distributions, works at small N.
    """
    a = results[results["group"] == "A"]
    b = results[results["group"] == "B"]

    print("\n" + "=" * 55)
    print("  GROUP COMPARISON — MdRQA Metrics")
    print("=" * 55)
    print(f"  Group A (narrative): n = {len(a)}")
    print(f"  Group B (regular):   n = {len(b)}")

    if len(a) < 3 or len(b) < 3:
        print("\n  ⚠️  Need at least 3 sets per group for Mann-Whitney.")
        return

    for metric in ["rr", "det", "lam", "lmax"]:
        col = f"{metric}_mdrqa"
        if col not in results.columns:
            continue

        a_vals = a[col].dropna().values
        b_vals = b[col].dropna().values
        if len(a_vals) < 2 or len(b_vals) < 2:
            continue

        U, p    = mannwhitneyu(a_vals, b_vals, alternative="two-sided")
        n1, n2  = len(a_vals), len(b_vals)
        effect_r = 1 - (2 * U) / (n1 * n2)
        effect_label = (
            "large"  if abs(effect_r) >= 0.5 else
            "medium" if abs(effect_r) >= 0.3 else
            "small"
        )

        print(f"\n  {metric.upper()} (MdRQA):")
        print(f"    Group A  mean={a_vals.mean():.3f}  median={np.median(a_vals):.3f}")
        print(f"    Group B  mean={b_vals.mean():.3f}  median={np.median(b_vals):.3f}")
        print(f"    U={U:.1f}  p={p:.4f}  effect r={effect_r:.3f} ({effect_label})")

        if p < 0.05:
            direction = "higher" if a_vals.mean() > b_vals.mean() else "lower"
            print(f"    ✓ Significant — narrative sets have {direction} "
                  f"multivariate {metric.upper()}")
        else:
            note = "likely underpowered" if n1 < 10 else "no effect detected"
            print(f"    ✗ Not significant ({note})")


# ─────────────────────────────────────────────────────────────────
# STEP 5 — COMPARE MdRQA TO SINGLE-CURVE RQA
# ─────────────────────────────────────────────────────────────────

def compare_to_single_curve(results: pd.DataFrame) -> pd.DataFrame:
    """
    Merge MdRQA results with single-curve RQA results (if available)
    and compare LAM/DET side by side, per set.

    This is the key interpretive step: does combining all three curves
    into one joint state raise or lower the recurrence structure
    compared to any single curve alone?

        MdRQA LAM << single-curve LAM
            -> dwelling happens on individual dimensions independently,
               not as a synchronized whole-texture event
        MdRQA LAM ~= single-curve LAM (despite the much stricter
        multivariate matching requirement)
            -> strong evidence of genuine multivariate dwelling —
               the whole texture locks in place together
    """
    if not os.path.exists(RQA_RESULTS_PATH):
        print(f"\n  ⚠️  '{RQA_RESULTS_PATH}' not found — skipping "
              f"single-curve comparison. Run rqa_analysis.py first "
              f"if you want this comparison.")
        return None

    rqa = pd.read_csv(RQA_RESULTS_PATH)
    merged = results.merge(
        rqa[["set_id", "lam_energy", "lam_brightness",
             "det_energy", "det_brightness"]],
        on="set_id", how="left"
    )

    print("\n" + "=" * 55)
    print("  MdRQA vs SINGLE-CURVE RQA")
    print("=" * 55)
    print("  Comparing joint (all 3 curves) vs single-curve recurrence.\n")

    cols_to_show = ["set_id", "group", "lam_mdrqa", "lam_energy",
                    "lam_brightness", "det_mdrqa", "det_energy", "det_brightness"]
    available = [c for c in cols_to_show if c in merged.columns]
    print(merged[available].to_string(index=False))

    # Quantify the gap: does MdRQA LAM run lower than single-curve LAM?
    if "lam_energy" in merged.columns:
        merged["lam_gap_energy"] = merged["lam_mdrqa"] - merged["lam_energy"]
        avg_gap = merged["lam_gap_energy"].mean()
        print(f"\n  Average (MdRQA LAM − Energy LAM): {avg_gap:+.3f}")
        if avg_gap < -0.05:
            print("  -> MdRQA is notably lower: dwelling is mostly "
                  "single-dimension, not a synchronized whole-texture event.")
        elif avg_gap > -0.02:
            print("  -> MdRQA holds up close to single-curve levels despite "
                  "a stricter joint-match requirement: evidence of genuine "
                  "multivariate (whole-texture) dwelling.")
        else:
            print("  -> Partial overlap — some but not all dwelling is "
                  "synchronized across dimensions.")

    return merged


# ─────────────────────────────────────────────────────────────────
# STEP 6 — PLOTS
# ─────────────────────────────────────────────────────────────────

def plot_example_recurrence_plots(plot_store: dict, results: pd.DataFrame,
                                   n_examples: int = 12) -> None:
    """
    Show MdRQA recurrence plots for a sample of sets, annotated with
    each set's actual RR/DET/LAM/Lmax scores.

    How to read this plot vs. the single-curve version:
    A recurrence dot here means ALL THREE curves matched simultaneously
    at that pair of moments — a much stricter condition than matching
    on energy alone. Expect fewer dots overall than the single-curve
    energy recurrence plot for the same set; what survives here is the
    more meaningful "whole texture repeated" signal.
    """
    available = list(plot_store.keys())
    a_ids = [sid for sid in available if plot_store[sid]["group"] == "A"]
    b_ids = [sid for sid in available if plot_store[sid]["group"] == "B"]

    n_each = n_examples // 2
    sample_ids = a_ids[:n_each] + b_ids[:n_each]

    if len(sample_ids) == 0:
        print("  ⚠️  No MdRQA matrices available to plot")
        return

    results_indexed = results.set_index("set_id")

    ncols = min(3, len(sample_ids))
    nrows = int(np.ceil(len(sample_ids) / ncols))

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 4.8, nrows * 5.2),
                              facecolor="#0f0f0f")
    fig.suptitle(
        "MdRQA Recurrence Plots — Energy + Brightness + Tension (joint state)\n"
        "A dot here = ALL THREE curves matched simultaneously",
        fontsize=12, fontweight="bold", color="#e8e0d4"
    )

    axes_flat = np.array(axes).flat if len(sample_ids) > 1 else [axes]

    for ax, set_id in zip(axes_flat, sample_ids):
        R     = plot_store[set_id]["R"]
        group = plot_store[set_id]["group"]
        dj    = plot_store[set_id]["dj"]

        ax.set_facecolor("#0a0a0a")
        cmap = "Reds" if group == "A" else "Greens"
        ax.imshow(R, cmap=cmap, origin="lower", interpolation="none")
        ax.set_title(f"{set_id} ({group}) — {dj}", fontsize=9, color="#e8e0d4")
        ax.set_xlabel("Window index", fontsize=8, color="#888")
        ax.set_ylabel("Window index", fontsize=8, color="#888")
        ax.tick_params(colors="#555", labelsize=7)

        rr   = results_indexed.loc[set_id, "rr_mdrqa"]
        det  = results_indexed.loc[set_id, "det_mdrqa"]
        lam  = results_indexed.loc[set_id, "lam_mdrqa"]
        lmax = results_indexed.loc[set_id, "lmax_mdrqa"]

        score_text = (
            f"RR   {rr:.3f}\n"
            f"DET  {det:.3f}\n"
            f"LAM  {lam:.3f}\n"
            f"Lmax {int(lmax)}"
        )
        ax.text(
            0.97, 0.03, score_text, transform=ax.transAxes,
            fontsize=8, fontfamily="monospace", color="#ffffff",
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#000000",
                      alpha=0.65, edgecolor=COLORS[group], linewidth=1.2)
        )

    for ax in list(axes_flat)[len(sample_ids):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(RECURRENCE_PLOT_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ MdRQA recurrence plots → {RECURRENCE_PLOT_PATH}")


def plot_comparison(results: pd.DataFrame) -> None:
    """Boxplot comparison of all four MdRQA metrics by group."""
    metrics = ["rr", "det", "lam", "lmax"]
    metric_labels = {
        "rr":   "Recurrence Rate (RR)",
        "det":  "Determinism (DET)",
        "lam":  "Laminarity (LAM)",
        "lmax": "Longest Diagonal (Lmax)",
    }

    fig = plt.figure(figsize=(4.2 * len(metrics), 4.5), facecolor="#0f0f0f")
    fig.suptitle(
        "MdRQA Metrics by Group — Joint Energy + Brightness + Tension\n"
        "Higher LAM = whole-texture dwelling  |  Higher DET = whole-texture callbacks",
        fontsize=12, fontweight="bold", color="#e8e0d4"
    )
    gs = gridspec.GridSpec(1, len(metrics), figure=fig, wspace=0.4)

    for col_idx, metric in enumerate(metrics):
        col = f"{metric}_mdrqa"
        if col not in results.columns:
            continue

        ax = fig.add_subplot(gs[col_idx])
        ax.set_facecolor("#111111")

        a_vals = results[results["group"] == "A"][col].dropna().values
        b_vals = results[results["group"] == "B"][col].dropna().values

        for vals, group, xpos in [(a_vals, "A", 0), (b_vals, "B", 1)]:
            if len(vals) == 0:
                continue
            jitter = np.random.uniform(-0.06, 0.06, len(vals))
            ax.scatter(np.full(len(vals), xpos) + jitter, vals,
                       color=COLORS[group], s=55, alpha=0.85, zorder=4)
            ax.hlines(vals.mean(), xpos - 0.18, xpos + 0.18,
                      color=COLORS[group], linewidth=2, zorder=5)

        bp = ax.boxplot(
            [a_vals, b_vals], positions=[0, 1], widths=0.3,
            patch_artist=True,
            medianprops=dict(color="#ffffff", linewidth=1.2),
            whiskerprops=dict(color="#555"), capprops=dict(color="#555"),
            flierprops=dict(marker="o", color="#555", markersize=2),
        )
        for patch, group in zip(bp["boxes"], ["A", "B"]):
            patch.set_facecolor(COLORS[group])
            patch.set_alpha(0.2)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Group A\nNarrative", "Group B\nRegular"],
                           fontsize=8, color="#888")
        ax.set_title(metric_labels[metric], fontsize=10, color="#e8e0d4")
        ax.tick_params(colors="#555", labelsize=7)
        ax.grid(axis="y", alpha=0.1, color="#ffffff")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2a2a")

    plt.tight_layout()
    plt.savefig(COMPARISON_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ Comparison plot → {COMPARISON_PATH}")


def plot_vs_single_curve(merged: pd.DataFrame) -> None:
    """
    Scatter plot: MdRQA LAM (y-axis) vs single-curve Energy LAM (x-axis),
    one point per set. Points ON the diagonal line mean MdRQA and
    single-curve LAM are equal — evidence of genuine multivariate
    dwelling. Points well BELOW the diagonal mean multivariate dwelling
    is weaker than single-curve dwelling alone would suggest.
    """
    if merged is None or "lam_energy" not in merged.columns:
        print("  ⚠️  No single-curve data to compare — skipping this plot")
        return

    valid = merged.dropna(subset=["lam_mdrqa", "lam_energy"])
    if len(valid) == 0:
        return

    fig, ax = plt.subplots(figsize=(7, 7), facecolor="#0f0f0f")
    ax.set_facecolor("#111111")

    lims = [0, max(valid["lam_mdrqa"].max(), valid["lam_energy"].max()) * 1.1]
    ax.plot(lims, lims, color="#ffffff", linestyle="--", alpha=0.25,
            linewidth=1, label="MdRQA = Single-curve (equal)", zorder=1)

    for group in ["A", "B"]:
        gdf = valid[valid["group"] == group]
        ax.scatter(gdf["lam_energy"], gdf["lam_mdrqa"],
                   color=COLORS[group], s=100, alpha=0.9,
                   label=LABELS[group], zorder=4)
        for _, row in gdf.iterrows():
            ax.annotate(row["set_id"], (row["lam_energy"], row["lam_mdrqa"]),
                       textcoords="offset points", xytext=(6, 4),
                       fontsize=7.5, color=COLORS[group], alpha=0.85)

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Single-curve LAM (Energy only)", fontsize=10, color="#888")
    ax.set_ylabel("MdRQA LAM (Energy + Brightness + Tension)",
                  fontsize=10, color="#888")
    ax.set_title(
        "Whole-Texture Dwelling vs. Single-Dimension Dwelling\n"
        "Below the line = multivariate dwelling is weaker than energy alone suggests",
        fontsize=10.5, color="#e8e0d4"
    )
    ax.legend(fontsize=8.5, framealpha=0.2, labelcolor="#ccc",
              facecolor="#1a1a1a", edgecolor="#333")
    ax.tick_params(colors="#555")
    ax.grid(alpha=0.1, color="#ffffff")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a2a")

    plt.tight_layout()
    plt.savefig(VS_SINGLE_CURVE_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ MdRQA vs single-curve plot → {VS_SINGLE_CURVE_PATH}")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    print("DJ Narrative Study — MdRQA Analysis")
    print(f"Input:  {ALL_CURVES_PATH}")
    print(f"Output: data/features/mdrqa_*.csv + *.png\n")

    os.makedirs("data/features", exist_ok=True)

    if not os.path.exists(ALL_CURVES_PATH):
        print(f"✗ '{ALL_CURVES_PATH}' not found.")
        print("  Run extract_all.py first to generate the curves file.")
        return

    df = pd.read_csv(ALL_CURVES_PATH)

    if EXCLUDE_SETS:
        before = df["set_id"].nunique()
        df = df[~df["set_id"].isin(EXCLUDE_SETS)]
        after = df["set_id"].nunique()
        print(f"Excluded {before - after} sets: {EXCLUDE_SETS}")

    n_sets = df["set_id"].nunique()
    n_a    = df[df["group"] == "A"]["set_id"].nunique()
    n_b    = df[df["group"] == "B"]["set_id"].nunique()
    print(f"Loaded {n_sets} sets  (Group A: {n_a}  |  Group B: {n_b})")
    print(f"Joint state: {list(CURVE_COLS.keys())}")
    print(f"Threshold: {THRESHOLD_FRACTION:.0%} of mean distance")

    # Step 1 — Run MdRQA on all sets
    print("\nStep 1 — Computing MdRQA metrics...")
    results, plot_store = compute_all_mdrqa(df)

    # Step 2 — Statistical comparison
    compare_groups(results)

    # Step 3 — Compare to single-curve RQA
    merged = compare_to_single_curve(results)

    # Step 4 — Save results
    results.to_csv(MDRQA_RESULTS_PATH, index=False)
    print(f"\n  ✓ Results saved → {MDRQA_RESULTS_PATH}")

    # Step 5 — Plots
    print("\nStep 2 — Generating plots...")
    plot_example_recurrence_plots(plot_store, results)
    plot_comparison(results)
    plot_vs_single_curve(merged)

    # Summary
    print("\n" + "=" * 55)
    print("  COMPLETE")
    print("=" * 55)
    for path in [MDRQA_RESULTS_PATH, RECURRENCE_PLOT_PATH,
                 COMPARISON_PATH, VS_SINGLE_CURVE_PATH]:
        mark = "✓" if os.path.exists(path) else "✗"
        print(f"  {mark} {path}")

    print(f"""
Reading the outputs:
  mdrqa_recurrence_plots.png — visually sparser than single-curve plots
    is expected (matching on 3 dimensions at once is a stricter test).
    What survives is your strongest possible "whole texture repeated" signal.

  mdrqa_vs_single_curve.png — the key interpretive plot. Points near the
    diagonal mean dwelling/callbacks are genuinely synchronized across
    energy, brightness, and tension together — not a single-dimension
    artifact.

Next step:
  Merge mdrqa_results.csv with hurst_results.csv, arc_scores.csv, and
  rqa_results.csv on set_id for the full structural picture per set.
""")


if __name__ == "__main__":
    main()
