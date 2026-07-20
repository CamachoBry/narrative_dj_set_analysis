"""
stats_summary.py
DJ Narrative Study — Unified Mann-Whitney Statistical Summary

Reads from: data/features/hurst_results.csv   (from hurst_analysis.py)
            data/features/arc_scores.csv       (from arc_analysis.py)
            data/features/rqa_results.csv       (from rqa_analysis.py)
Writes to:  data/features/stats_summary.csv
            data/features/stats_summary.png

Run:
    python stats_summary.py

What this file does:
    Pulls together every metric computed across your three analyses
    (Hurst, arc shape, RQA) and runs one consistent Mann-Whitney U test
    with effect size on each of them. This is the single place to look
    to see, across everything you've measured, what separates Group A
    from Group B and how strongly.

Any file that isn't found is skipped gracefully — you don't need to
have run all three analyses to use this script, but the summary will
only include what's available.

Why Mann-Whitney U instead of a t-test:
    - No assumption of normality, which matters with small N
    - Works fine with n as low as 3 per group
    - Tests whether one group's values tend to rank higher than the
      other's, rather than comparing means directly

Effect size (rank-biserial correlation, r):
    r = 1 - (2U) / (n1 * n2)
    |r| ~ 0.1  small
    |r| ~ 0.3  medium
    |r| ~ 0.5  large
    Effect size matters more than the p-value at this sample size —
    a small N can produce a non-significant p-value even when the
    underlying effect is real and large. Report both, and don't treat
    p >= 0.05 as proof of "no effect."
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

HURST_PATH   = "data/features/hurst_results.csv"
ARC_PATH     = "data/features/arc_scores.csv"
RQA_PATH     = "data/features/rqa_results.csv"

SUMMARY_CSV_PATH = "data/features/stats_summary.csv"
SUMMARY_PLOT_PATH = "data/features/stats_summary.png"

# Optional: exclude sets with known data-quality issues from ALL
# comparisons in this summary (e.g. unreliable DFA fits).
# Set to [] to include everything.
EXCLUDE_SETS = ['A01', 'A03', 'B08']   # e.g. ['A01', 'A03', 'B08']

COLORS = {"A": "#8B3A3A", "B": "#4A6741"}

# Which columns to test from each source file, and a short label
# for the summary table. Only columns that actually exist in the
# loaded file will be tested — missing ones are skipped silently.
METRIC_SPEC = {
    "hurst": {
        "path": HURST_PATH,
        "columns": {
            "hurst_energy":      "Hurst — Energy",
            "hurst_brightness":  "Hurst — Brightness",
            "hurst_tension":     "Hurst — Tension",
        },
    },
    "arc": {
        "path": ARC_PATH,
        "columns": {
            "mode_1": "Arc — Mode 1 (rise/fall)",
            "mode_2": "Arc — Mode 2 (fall-rise/rise-fall)",
            "mode_3": "Arc — Mode 3 (Cinderella/Oedipus)",
        },
    },
    "rqa": {
        "path": RQA_PATH,
        "columns": {
            "rr_energy":       "RQA — RR (Energy)",
            "det_energy":      "RQA — DET (Energy)",
            "lam_energy":      "RQA — LAM (Energy)",
            "lmax_energy":     "RQA — Lmax (Energy)",
            "rr_brightness":   "RQA — RR (Brightness)",
            "det_brightness":  "RQA — DET (Brightness)",
            "lam_brightness":  "RQA — LAM (Brightness)",
            "lmax_brightness": "RQA — Lmax (Brightness)",
        },
    },
}


# ─────────────────────────────────────────────────────────────────
# STEP 1 — LOAD AND MERGE
# ─────────────────────────────────────────────────────────────────

def load_source(path: str, label: str) -> pd.DataFrame:
    """Load one results file if it exists, otherwise return None with a note."""
    if not os.path.exists(path):
        print(f"  ⚠️  '{path}' not found — skipping {label} metrics")
        return None
    df = pd.read_csv(path)
    print(f"  ✓ Loaded {label}: {df['set_id'].nunique()} sets  ({path})")
    return df


def apply_exclusions(df: pd.DataFrame) -> pd.DataFrame:
    """Drop any sets in EXCLUDE_SETS, if configured."""
    if not EXCLUDE_SETS or df is None:
        return df
    before = df["set_id"].nunique()
    df = df[~df["set_id"].isin(EXCLUDE_SETS)]
    after = df["set_id"].nunique()
    if before != after:
        print(f"    Excluded {before - after} set(s): "
              f"{[s for s in EXCLUDE_SETS if s in df['set_id'].values or True]}")
    return df


# ─────────────────────────────────────────────────────────────────
# STEP 2 — MANN-WHITNEY + EFFECT SIZE
# ─────────────────────────────────────────────────────────────────

def mann_whitney_effect(a_vals: np.ndarray, b_vals: np.ndarray) -> dict:
    """
    Run Mann-Whitney U and compute rank-biserial effect size.

    Returns a dict with everything needed for both the printed
    summary and the plot: sample sizes, group means/medians, U,
    p-value, effect size, and a plain-language effect label.

    Handles small-N gracefully — if either group has fewer than
    2 valid values, returns a row flagged as untestable rather
    than raising an error, so one thin metric doesn't crash the
    whole summary run.
    """
    n1, n2 = len(a_vals), len(b_vals)

    if n1 < 2 or n2 < 2:
        return {
            "n_a": n1, "n_b": n2,
            "mean_a": np.mean(a_vals) if n1 else np.nan,
            "mean_b": np.mean(b_vals) if n2 else np.nan,
            "median_a": np.median(a_vals) if n1 else np.nan,
            "median_b": np.median(b_vals) if n2 else np.nan,
            "U": np.nan, "p_value": np.nan,
            "effect_r": np.nan, "effect_label": "untestable (n<2)",
            "direction": "n/a", "significant": False,
        }

    U, p = mannwhitneyu(a_vals, b_vals, alternative="two-sided")
    effect_r = 1 - (2 * U) / (n1 * n2)
    abs_r = abs(effect_r)

    effect_label = (
        "large"  if abs_r >= 0.5 else
        "medium" if abs_r >= 0.3 else
        "small"  if abs_r >= 0.1 else
        "negligible"
    )

    direction = "A > B" if np.mean(a_vals) > np.mean(b_vals) else "A < B"

    return {
        "n_a": n1, "n_b": n2,
        "mean_a": round(float(np.mean(a_vals)), 4),
        "mean_b": round(float(np.mean(b_vals)), 4),
        "median_a": round(float(np.median(a_vals)), 4),
        "median_b": round(float(np.median(b_vals)), 4),
        "U": round(float(U), 2),
        "p_value": round(float(p), 4),
        "effect_r": round(float(effect_r), 4),
        "effect_label": effect_label,
        "direction": direction,
        "significant": bool(p < 0.05),
    }


# ─────────────────────────────────────────────────────────────────
# STEP 3 — RUN ACROSS ALL SOURCES
# ─────────────────────────────────────────────────────────────────

def run_all_tests() -> pd.DataFrame:
    """
    Load each source file, run Mann-Whitney + effect size on every
    configured column, and combine into one long-format results table.

    One row per metric, with source file, group stats, test stats,
    and a plain-language interpretation.
    """
    rows = []

    for source_name, spec in METRIC_SPEC.items():
        df = load_source(spec["path"], source_name)
        df = apply_exclusions(df)
        if df is None:
            continue

        for col, label in spec["columns"].items():
            if col not in df.columns:
                continue

            a_vals = df[df["group"] == "A"][col].dropna().values
            b_vals = df[df["group"] == "B"][col].dropna().values

            result = mann_whitney_effect(a_vals, b_vals)
            result["source"] = source_name
            result["metric"] = label
            result["column"] = col
            rows.append(result)

    if not rows:
        raise RuntimeError(
            "No metrics found. Run hurst_analysis.py, arc_analysis.py, "
            "and/or rqa_analysis.py first."
        )

    results = pd.DataFrame(rows)
    ordered_cols = [
        "source", "metric", "column",
        "n_a", "n_b", "mean_a", "mean_b", "median_a", "median_b",
        "U", "p_value", "effect_r", "effect_label", "direction", "significant",
    ]
    return results[ordered_cols]


# ─────────────────────────────────────────────────────────────────
# STEP 4 — PRINT SUMMARY
# ─────────────────────────────────────────────────────────────────

def print_summary(results: pd.DataFrame) -> None:
    """
    Print a readable, ranked summary to console — strongest effects
    first, so the most important results are the ones you see without
    scrolling.
    """
    print("\n" + "=" * 70)
    print("  MANN-WHITNEY SUMMARY — Ranked by Effect Size")
    print("=" * 70)

    ranked = results.copy()
    ranked["abs_effect"] = ranked["effect_r"].abs()
    ranked = ranked.sort_values("abs_effect", ascending=False)

    for _, row in ranked.iterrows():
        if pd.isna(row["effect_r"]):
            print(f"\n  {row['metric']:38s}  —  untestable "
                  f"(n_a={row['n_a']}, n_b={row['n_b']})")
            continue

        sig_marker = "✓" if row["significant"] else "✗"
        print(f"\n  {row['metric']}")
        print(f"    Group A (n={row['n_a']}): mean={row['mean_a']:.3f}  "
              f"median={row['median_a']:.3f}")
        print(f"    Group B (n={row['n_b']}): mean={row['mean_b']:.3f}  "
              f"median={row['median_b']:.3f}")
        print(f"    U={row['U']:.1f}  p={row['p_value']:.4f}  "
              f"effect r={row['effect_r']:+.3f} ({row['effect_label']})  "
              f"{sig_marker}")
        print(f"    Direction: {row['direction']}")

    # ── Top-line summary ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  QUICK REFERENCE")
    print("=" * 70)

    testable = results.dropna(subset=["effect_r"])
    sig = testable[testable["significant"]]
    large_effect = testable[testable["effect_r"].abs() >= 0.5]

    print(f"\n  Metrics tested:              {len(testable)}")
    print(f"  Statistically significant:   {len(sig)}  (p < 0.05)")
    print(f"  Large effect size (|r|>=0.5): {len(large_effect)}")

    if len(large_effect) > 0:
        print(f"\n  Strongest effects, regardless of significance:")
        top = large_effect.reindex(
            large_effect["effect_r"].abs().sort_values(ascending=False).index
        )
        for _, row in top.iterrows():
            sig_note = "significant" if row["significant"] else "not significant — worth more samples"
            print(f"    {row['metric']:38s}  r={row['effect_r']:+.3f}  ({sig_note})")


# ─────────────────────────────────────────────────────────────────
# STEP 5 — PLOT
# ─────────────────────────────────────────────────────────────────

def plot_effect_sizes(results: pd.DataFrame) -> None:
    """
    Horizontal bar chart of effect sizes for every tested metric,
    ranked largest to smallest. This is the one plot to show someone
    who wants the whole study's evidence at a glance.

    Bar color: red = Group A higher, green = Group B higher
    Bar opacity: solid = statistically significant, faded = not
    Reference lines at |r| = 0.1 / 0.3 / 0.5 mark the small/medium/large
    effect size thresholds.
    """
    plot_df = results.dropna(subset=["effect_r"]).copy()
    if len(plot_df) == 0:
        print("  ⚠️  No testable metrics — skipping plot")
        return

    plot_df = plot_df.sort_values("effect_r", key=lambda s: s.abs())

    fig, ax = plt.subplots(
        figsize=(10, max(4, 0.45 * len(plot_df))),
        facecolor="#0f0f0f"
    )
    ax.set_facecolor("#111111")

    y_pos = np.arange(len(plot_df))

    for i, (_, row) in enumerate(plot_df.iterrows()):
        color = COLORS["A"] if row["effect_r"] > 0 else COLORS["B"]
        alpha = 0.95 if row["significant"] else 0.35
        ax.barh(i, row["effect_r"], color=color, alpha=alpha,
                edgecolor="white", linewidth=0.4, height=0.65)

        # p-value annotation at the end of each bar
        p_text = f"p={row['p_value']:.3f}" if not pd.isna(row["p_value"]) else "n/a"
        x_text = row["effect_r"] + (0.02 if row["effect_r"] >= 0 else -0.02)
        ha = "left" if row["effect_r"] >= 0 else "right"
        ax.text(x_text, i, p_text, va="center", ha=ha,
                fontsize=7.5, color="#aaaaaa")

    # Reference lines for effect size thresholds
    for threshold, label in [(0.1, "small"), (0.3, "medium"), (0.5, "large")]:
        for sign in [1, -1]:
            ax.axvline(sign * threshold, color="#ffffff",
                       linestyle=":", alpha=0.15, linewidth=1)

    ax.axvline(0, color="#ffffff", alpha=0.3, linewidth=1)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["metric"], fontsize=9, color="#ccc")
    ax.set_xlabel("Effect size (rank-biserial r)\n"
                  "Negative = Group B higher   |   Positive = Group A higher",
                  fontsize=9, color="#888")
    ax.set_title(
        "Effect Sizes — All Metrics, Ranked\n"
        "Solid = significant (p<0.05)   |   Faded = not significant\n"
        "Dotted lines mark small (0.1) / medium (0.3) / large (0.5) effect thresholds",
        fontsize=11, fontweight="bold", color="#e8e0d4", pad=12
    )
    ax.tick_params(colors="#555")
    ax.grid(axis="x", alpha=0.1, color="#ffffff")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a2a")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLORS["A"], alpha=0.95, label="Group A higher (significant)"),
        Patch(facecolor=COLORS["A"], alpha=0.35, label="Group A higher (n.s.)"),
        Patch(facecolor=COLORS["B"], alpha=0.95, label="Group B higher (significant)"),
        Patch(facecolor=COLORS["B"], alpha=0.35, label="Group B higher (n.s.)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=7.5,
              framealpha=0.2, labelcolor="#ccc", facecolor="#1a1a1a",
              edgecolor="#333")

    plt.tight_layout()
    plt.savefig(SUMMARY_PLOT_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"\n  ✓ Effect size plot → {SUMMARY_PLOT_PATH}")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    print("DJ Narrative Study — Unified Statistical Summary")
    print(f"Testing metrics from: hurst_results.csv, arc_scores.csv, rqa_results.csv\n")

    os.makedirs("data/features", exist_ok=True)

    if EXCLUDE_SETS:
        print(f"Excluding sets from all comparisons: {EXCLUDE_SETS}\n")

    print("Loading sources...")
    results = run_all_tests()

    print_summary(results)

    results.to_csv(SUMMARY_CSV_PATH, index=False)
    print(f"\n  ✓ Full results saved → {SUMMARY_CSV_PATH}")

    plot_effect_sizes(results)

    print("\n" + "=" * 70)
    print("  COMPLETE")
    print("=" * 70)
    print(f"""
Reading the outputs:
  stats_summary.csv  — every metric tested, with full stats, sortable
  stats_summary.png  — one bar chart ranking every effect size found

How to use this:
  - Effect size (r) matters more than p-value at this sample size.
    A metric with a large effect but p >= 0.05 is a promising signal
    that needs more sets, not a disproven hypothesis.
  - Solid bars in the plot are your most defensible claims right now.
  - Faded bars with large effect size are your best candidates for
    "collect more data on this specific metric next."
""")


if __name__ == "__main__":
    main()
