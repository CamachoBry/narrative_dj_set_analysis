"""
arc_analysis.py
DJ Narrative Study — SVD Arc Decomposition

Reads from: data/features/all_curves.csv  (produced by extract_all.py)
Writes to:  data/features/arc_scores.csv
            data/features/arc_modes.png
            data/features/arc_space.png
            data/features/arc_overlay.png

Run:
    python arc_analysis.py

What this file does:
    1. Normalizes every set's energy curve to 100 points
       (so all sets are comparable regardless of duration)
    2. Runs SVD to find the dominant arc shapes in the corpus
    3. Projects each set onto those shapes to get arc scores
    4. Classifies each set using Reagan et al.'s six arc types
    5. Compares Group A vs Group B in arc shape space
    6. Tests whether groups differ statistically on each mode

Reagan et al. (2016) found six universal story arc shapes in 1327 novels.
We borrow that taxonomy here as a pre-defined classification framework
rather than discovering shapes from scratch — which reduces the sample
size requirement from 200+ to 6-10 for classification purposes.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.interpolate import interp1d
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

ALL_CURVES_PATH  = "data/features/all_curves.csv"
ARC_SCORES_PATH  = "data/features/arc_scores.csv"
MODES_PLOT_PATH  = "data/features/arc_modes.png"
SPACE_PLOT_PATH  = "data/features/arc_space.png"
OVERLAY_PLOT_PATH = "data/features/arc_overlay.png"

# Number of points to normalize every curve to.
# 100 is the Reagan et al. convention — each point = 1% of set duration.
N_POINTS = 100

# How many SVD modes to retain for analysis.
# First 3 typically explain 70-90% of variance and map to Reagan's shapes.
N_MODES = 3

# Colors
COLORS = {"A": "#8B3A3A", "B": "#4A6741"}
LABELS = {"A": "Group A — Narrative", "B": "Group B — Regular"}

# Reagan arc shape labels for mode sign combinations
# Mode 1: + = rise (rags-to-riches),   - = fall (tragedy)
# Mode 2: + = fall-rise (man-in-hole), - = rise-fall (icarus)
# Mode 3: + = rise-fall-rise (cinderella), - = fall-rise-fall (oedipus)
ARC_QUADRANT_LABELS = {
    ( 1,  1): "Man-in-a-hole\n(fall → rise)",
    ( 1, -1): "Icarus\n(rise → fall)",
    (-1,  1): "Tragedy\n(fall)",
    (-1, -1): "Rags-to-riches\n(rise)",
}


# ─────────────────────────────────────────────────────────────────
# STEP 1 — LOAD AND NORMALIZE CURVES
# ─────────────────────────────────────────────────────────────────

def load_and_normalize(path: str, n_points: int = N_POINTS) -> tuple:
    """
    Load all_curves.csv and normalize each set's energy curve to
    a fixed number of points via linear interpolation.

    Why normalize length?
    SVD requires a matrix where every row has the same number of columns.
    Sets vary in duration — a 90min set has 180 windows, a 2hr set has 240.
    Interpolating to N_POINTS maps position 50 to "halfway through the set"
    for every set, making arc shapes directly comparable.

    Why z-score within each set?
    Two sets may have identical shapes but different absolute energy levels
    (one DJ plays louder). Z-scoring within each set removes the level
    difference and keeps only the shape, which is what arc analysis cares about.

    Returns
    -------
    X        : (n_sets, n_points) numpy array — normalized arc matrix
    meta_df  : DataFrame with set_id, group, dj per row
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"'{path}' not found.\n"
            "Run extract_all.py first to generate the curves file."
        )

    df = pd.read_csv(path)
    sets = (
        df.groupby("set_id")[["group", "dj"]]
        .first()
        .reset_index()
        .sort_values(["group", "set_id"])
        .reset_index(drop=True)
    )

    rows = []
    x_new = np.linspace(0, 1, n_points)

    for _, row in sets.iterrows():
        energy = df[df["set_id"] == row["set_id"]]["energy_db"].values

        if len(energy) < 4:
            print(f"  ⚠️  {row['set_id']} — only {len(energy)} windows, skipping")
            sets = sets[sets["set_id"] != row["set_id"]]
            continue

        # Interpolate to fixed length
        x_orig = np.linspace(0, 1, len(energy))
        normed = interp1d(x_orig, energy, kind="linear")(x_new)

        # Z-score within set — removes level, keeps shape
        std = normed.std()
        if std > 0:
            normed = (normed - normed.mean()) / std
        else:
            normed = normed - normed.mean()

        rows.append(normed)

    X = np.array(rows)
    print(f"Arc matrix: {X.shape[0]} sets × {X.shape[1]} time points")
    return X, sets.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────
# STEP 2 — SVD DECOMPOSITION
# ─────────────────────────────────────────────────────────────────

def run_svd(X: np.ndarray) -> tuple:
    """
    Decompose the arc matrix using Singular Value Decomposition.

    X = U @ diag(S) @ Vt

    U   : (n_sets, n_sets)   — each set's coordinates in mode space
    S   : (n_modes,)         — singular values (importance of each mode)
    Vt  : (n_modes, n_points) — the arc shape modes themselves

    The right singular vectors (rows of Vt) are the fundamental arc shapes.
    Think of them as basis curves — every set's energy arc is a weighted
    combination of these basis shapes.

    The scores for each set (U[:, i] * S[i]) tell you how strongly
    that set resembles each mode shape. Positive score = resembles the
    mode. Negative score = resembles its mirror image.
    """
    U, S, Vt = np.linalg.svd(X, full_matrices=False)

    variance_explained = (S ** 2) / (S ** 2).sum()
    cumulative_var     = np.cumsum(variance_explained)

    print("\nVariance explained by SVD mode:")
    for i in range(min(6, len(S))):
        bar = "█" * int(variance_explained[i] * 40)
        print(f"  Mode {i+1}: {variance_explained[i]:.1%}  {bar}  "
              f"(cumulative: {cumulative_var[i]:.1%})")

    # Scores: how much each set loads onto each mode
    # Shape: (n_sets, n_modes)
    scores = U[:, :N_MODES] * S[:N_MODES]

    return Vt, S, variance_explained, scores


# ─────────────────────────────────────────────────────────────────
# STEP 3 — CLASSIFY ARC TYPES
# ─────────────────────────────────────────────────────────────────

def classify_arc(m1: float, m2: float, m3: float) -> str:
    """
    Map SVD mode scores to one of Reagan's six arc types.

    The classification is based on which mode dominates (largest
    absolute score) and the sign of that mode.

    This is an approximation — with small corpora, SVD modes may
    not align perfectly with Reagan's six shapes. Use the scatter
    plot in arc_space.png to verify the interpretation visually.
    """
    abs_scores = [abs(m1), abs(m2), abs(m3)]
    dominant   = np.argmax(abs_scores)

    if dominant == 0:
        return "Rags-to-riches (rise)" if m1 > 0 else "Tragedy (fall)"
    elif dominant == 1:
        return "Man-in-a-hole (fall→rise)" if m2 > 0 else "Icarus (rise→fall)"
    else:
        return "Cinderella (rise→fall→rise)" if m3 > 0 else "Oedipus (fall→rise→fall)"


def build_scores_df(meta_df: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Combine metadata with arc scores into one DataFrame."""
    df = meta_df.copy()
    for i in range(N_MODES):
        df[f"mode_{i+1}"] = scores[:, i]

    df["arc_type"] = df.apply(
        lambda r: classify_arc(r["mode_1"], r["mode_2"], r["mode_3"]),
        axis=1
    )
    return df


# ─────────────────────────────────────────────────────────────────
# STEP 4 — STATISTICAL COMPARISON
# ─────────────────────────────────────────────────────────────────

def compare_groups(scores_df: pd.DataFrame) -> None:
    """
    Mann-Whitney U test comparing Group A vs Group B on each mode score.

    Mann-Whitney is used instead of t-test because:
    - No assumption of normality (important with small N)
    - Tests whether one group tends to have higher scores than the other
    - Works with 3+ observations per group

    Effect size r = 1 - (2U / n1*n2)
      r ≈ 0.1 : small
      r ≈ 0.3 : medium
      r ≈ 0.5 : large

    Interpreting the modes:
    Mode 1 difference → groups differ in whether they rise or fall overall
    Mode 2 difference → groups differ in whether they peak early or late
    Mode 3 difference → groups differ in sub-arc complexity (multi-peak)
    """
    a = scores_df[scores_df["group"] == "A"]
    b = scores_df[scores_df["group"] == "B"]

    print("\n" + "=" * 55)
    print("  STATISTICAL COMPARISON — Arc Mode Scores")
    print("=" * 55)
    print(f"  Group A (narrative): n = {len(a)}")
    print(f"  Group B (regular):   n = {len(b)}")

    if len(a) < 3 or len(b) < 3:
        print("\n  ⚠️  Need at least 3 sets per group for Mann-Whitney.")
        print("     Add more sets and re-run.")
        return

    for i in range(1, N_MODES + 1):
        col   = f"mode_{i}"
        a_vals = a[col].values
        b_vals = b[col].values

        U, p = mannwhitneyu(a_vals, b_vals, alternative="two-sided")
        n1, n2 = len(a_vals), len(b_vals)
        effect_r = 1 - (2 * U) / (n1 * n2)
        effect_label = (
            "large"  if abs(effect_r) >= 0.5 else
            "medium" if abs(effect_r) >= 0.3 else
            "small"
        )

        print(f"\n  Mode {i} scores:")
        print(f"    Group A mean: {a_vals.mean():+.3f}  "
              f"Group B mean: {b_vals.mean():+.3f}")
        print(f"    U = {U:.1f},  p = {p:.4f},  "
              f"effect r = {effect_r:.3f}  ({effect_label})")

        if p < 0.05:
            direction = "higher" if a_vals.mean() > b_vals.mean() else "lower"
            print(f"    ✓ Significant — narrative sets score {direction} on Mode {i}")
        else:
            print(f"    ✗ Not significant  "
                  f"({'likely underpowered' if len(a) < 10 else 'no effect detected'})")

    # Arc type distribution
    print("\n" + "=" * 55)
    print("  ARC TYPE DISTRIBUTION")
    print("=" * 55)
    crosstab = pd.crosstab(scores_df["arc_type"], scores_df["group"])
    print(crosstab.to_string())


# ─────────────────────────────────────────────────────────────────
# STEP 5 — PLOTS
# ─────────────────────────────────────────────────────────────────

def plot_modes(Vt: np.ndarray, variance_explained: np.ndarray) -> None:
    """
    Plot the SVD modes — the fundamental arc shapes found in the corpus.

    Each mode is plotted alongside its mirror image (positive and negative)
    because both represent valid arc shapes. Compare these visually to
    Reagan's shapes to interpret what each mode means for your corpus.

    x-axis: position in set (0% = opening, 100% = close)
    y-axis: z-scored energy (0 = set mean, +1 = one SD above mean)
    """
    x = np.linspace(0, 100, N_POINTS)
    n_modes = min(6, Vt.shape[0])

    reagan_hints = [
        "(+) Rags-to-riches  /  (−) Tragedy",
        "(+) Man-in-a-hole   /  (−) Icarus",
        "(+) Cinderella      /  (−) Oedipus",
        "Mode 4", "Mode 5", "Mode 6"
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor="#0f0f0f")
    fig.suptitle(
        "SVD Arc Modes — Fundamental Energy Shapes in This Corpus\n"
        "Compare to Reagan et al. (2016) six universal story shapes",
        fontsize=12, fontweight="bold", color="#e8e0d4"
    )

    for i, ax in enumerate(axes.flat):
        ax.set_facecolor("#111111")
        if i >= n_modes:
            ax.axis("off")
            continue

        mode = Vt[i]
        ax.plot(x,  mode, color="#8B3A3A", linewidth=2.5, label="positive arc")
        ax.plot(x, -mode, color="#4A6741", linewidth=2.5,
                linestyle="--", alpha=0.8, label="negative arc")
        ax.axhline(0, color="#ffffff", alpha=0.1, linewidth=0.8)
        ax.fill_between(x,  mode, 0, where=( mode > 0), color="#8B3A3A", alpha=0.08)
        ax.fill_between(x,  mode, 0, where=( mode < 0), color="#4A6741", alpha=0.08)

        ax.set_title(
            f"Mode {i+1}  —  {variance_explained[i]:.1%} of variance\n"
            f"{reagan_hints[i]}",
            fontsize=9, color="#e8e0d4", pad=6
        )
        ax.set_xlabel("Set position (%)", fontsize=8, color="#888")
        ax.set_ylabel("Energy (z-scored)", fontsize=8, color="#888")
        ax.tick_params(colors="#555")
        ax.grid(alpha=0.1, color="#ffffff")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2a2a")

        if i == 0:
            ax.legend(fontsize=7.5, framealpha=0.2,
                      labelcolor="#cccccc", facecolor="#1a1a1a",
                      edgecolor="#333")

    plt.tight_layout()
    plt.savefig(MODES_PLOT_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ Arc modes plot → {MODES_PLOT_PATH}")


def plot_arc_space(scores_df: pd.DataFrame) -> None:
    """
    Scatter plot of all sets in arc shape space (Mode 1 vs Mode 2).

    This is the main comparison visualization. Sets that are close
    together in this space have similar arc shapes. If Group A and B
    separate into different regions, their energy curves have structurally
    different shapes — not just different intensities.

    Quadrants correspond to Reagan's arc types:
      Top-left:     Man-in-a-hole (fall then rise)
      Top-right:    Rags-to-riches (steady rise)
      Bottom-left:  Tragedy (steady fall)
      Bottom-right: Icarus (rise then fall)
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), facecolor="#0f0f0f")
    fig.suptitle(
        "Arc Shape Space — Group A vs Group B\n"
        "Position = what kind of energy arc each set tells",
        fontsize=12, fontweight="bold", color="#e8e0d4"
    )

    # ── Left: Mode 1 vs Mode 2 scatter ──────────────────────────
    ax = axes[0]
    ax.set_facecolor("#111111")

    for group in ["A", "B"]:
        gdf = scores_df[scores_df["group"] == group]
        ax.scatter(
            gdf["mode_1"], gdf["mode_2"],
            color=COLORS[group], s=120, alpha=0.9,
            label=LABELS[group], zorder=4
        )
        for _, row in gdf.iterrows():
            ax.annotate(
                f"{row['set_id']}\n{row['dj'][:12]}",
                (row["mode_1"], row["mode_2"]),
                textcoords="offset points", xytext=(8, 5),
                fontsize=7, color=COLORS[group], alpha=0.85
            )

    ax.axhline(0, color="#ffffff", alpha=0.1, linewidth=1)
    ax.axvline(0, color="#ffffff", alpha=0.1, linewidth=1)

    # Quadrant labels
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    for (xpos, ypos, label) in [
        (0.25, 0.88, "Man-in-a-hole"),
        (0.75, 0.88, "Rags-to-riches"),
        (0.25, 0.06, "Tragedy"),
        (0.75, 0.06, "Icarus"),
    ]:
        ax.text(xpos, ypos, label, transform=ax.transAxes,
                fontsize=7.5, color="#555555", ha="center", style="italic")

    ax.set_xlabel("Mode 1 score  (+rise / −fall)", fontsize=10, color="#888")
    ax.set_ylabel("Mode 2 score  (+fall-rise / −rise-fall)", fontsize=10, color="#888")
    ax.set_title("Mode 1 vs Mode 2", fontsize=11, color="#e8e0d4")
    ax.legend(fontsize=9, framealpha=0.2, labelcolor="#cccccc",
              facecolor="#1a1a1a", edgecolor="#333")
    ax.tick_params(colors="#555")
    ax.grid(alpha=0.1, color="#ffffff")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a2a")

    # ── Right: Arc type bar chart ────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#111111")

    arc_counts = pd.crosstab(scores_df["arc_type"], scores_df["group"])

    # Ensure both groups are columns even if one has no sets of a type
    for g in ["A", "B"]:
        if g not in arc_counts.columns:
            arc_counts[g] = 0

    x_pos = np.arange(len(arc_counts))
    width = 0.35

    bars_a = ax2.bar(x_pos - width/2, arc_counts.get("A", 0),
                     width, color=COLORS["A"], alpha=0.75,
                     label=LABELS["A"], edgecolor="white", linewidth=0.5)
    bars_b = ax2.bar(x_pos + width/2, arc_counts.get("B", 0),
                     width, color=COLORS["B"], alpha=0.75,
                     label=LABELS["B"], edgecolor="white", linewidth=0.5)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(arc_counts.index, rotation=28, ha="right",
                         fontsize=8, color="#888")
    ax2.set_ylabel("Number of sets", fontsize=10, color="#888")
    ax2.set_title("Arc Type Distribution by Group", fontsize=11, color="#e8e0d4")
    ax2.legend(fontsize=9, framealpha=0.2, labelcolor="#cccccc",
               facecolor="#1a1a1a", edgecolor="#333")
    ax2.tick_params(colors="#555")
    ax2.grid(axis="y", alpha=0.1, color="#ffffff")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#2a2a2a")

    plt.tight_layout()
    plt.savefig(SPACE_PLOT_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ Arc space plot → {SPACE_PLOT_PATH}")


def plot_arc_overlay(X: np.ndarray, meta_df: pd.DataFrame) -> None:
    """
    Overlay all normalized energy arcs, one panel per group.

    This shows the raw shape diversity within each group before SVD.
    If Group A curves visually fan out less than Group B, they're
    more shape-homogeneous — they're all telling a similar story.

    The bold line is the group mean arc.
    """
    x = np.linspace(0, 100, N_POINTS)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True,
                              facecolor="#0f0f0f")
    fig.suptitle(
        "Normalized Energy Arcs by Group\n"
        "Bold = group mean  |  Thin = individual sets",
        fontsize=12, fontweight="bold", color="#e8e0d4"
    )

    for col, group in enumerate(["A", "B"]):
        ax = axes[col]
        ax.set_facecolor("#111111")

        mask = meta_df["group"].values == group
        group_curves = X[mask]

        # Individual set arcs
        for i, (curve, row) in enumerate(
            zip(group_curves, meta_df[mask].itertuples())
        ):
            ax.plot(x, curve, color=COLORS[group],
                    linewidth=1.0, alpha=0.35)
            # Label the end of each line
            ax.text(101, curve[-1], row.set_id,
                    fontsize=6.5, color=COLORS[group], alpha=0.6,
                    va="center")

        # Group mean arc
        if len(group_curves) > 0:
            mean_arc = group_curves.mean(axis=0)
            ax.plot(x, mean_arc, color=COLORS[group],
                    linewidth=3.0, alpha=0.95, label="Group mean")

        ax.axhline(0, color="#ffffff", alpha=0.08, linewidth=0.8)
        ax.set_title(f"Group {group} — {LABELS[group]}\n"
                     f"n = {mask.sum()} sets",
                     fontsize=11, color="#e8e0d4")
        ax.set_xlabel("Set position (%)", fontsize=10, color="#888")
        if col == 0:
            ax.set_ylabel("Energy (z-scored)", fontsize=10, color="#888")
        ax.legend(fontsize=9, framealpha=0.2, labelcolor="#cccccc",
                  facecolor="#1a1a1a", edgecolor="#333")
        ax.tick_params(colors="#555")
        ax.grid(alpha=0.1, color="#ffffff")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2a2a")

    plt.tight_layout()
    plt.savefig(OVERLAY_PLOT_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ Arc overlay plot → {OVERLAY_PLOT_PATH}")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    print("DJ Narrative Study — SVD Arc Decomposition")
    print(f"Input:  {ALL_CURVES_PATH}")
    print(f"Output: data/features/arc_*.csv + *.png")
    print()

    os.makedirs("data/features", exist_ok=True)

    # 1. Load and normalize
    print("Step 1 — Loading and normalizing curves...")
    X, meta_df = load_and_normalize(ALL_CURVES_PATH)

    n_a = (meta_df["group"] == "A").sum()
    n_b = (meta_df["group"] == "B").sum()
    print(f"  Group A: {n_a} sets  |  Group B: {n_b} sets")

    if len(meta_df) < 2:
        print("\n✗ Need at least 2 sets to run SVD. Add more sets and re-run.")
        return

    # 2. SVD
    print("\nStep 2 — Running SVD...")
    Vt, S, variance_explained, scores = run_svd(X)

    # 3. Build scores DataFrame and classify
    print("\nStep 3 — Classifying arc types...")
    scores_df = build_scores_df(meta_df, scores)

    print("\n  Arc classifications:")
    print(scores_df[["set_id", "group", "dj",
                      "mode_1", "mode_2", "mode_3", "arc_type"]]
          .to_string(index=False))

    # 4. Statistical comparison
    compare_groups(scores_df)

    # 5. Save scores
    scores_df.to_csv(ARC_SCORES_PATH, index=False)
    print(f"\n  ✓ Arc scores saved → {ARC_SCORES_PATH}")

    # 6. Plots
    print("\nStep 4 — Generating plots...")
    plot_modes(Vt, variance_explained)
    plot_arc_space(scores_df)
    plot_arc_overlay(X, meta_df)

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  COMPLETE")
    print("=" * 55)
    print(f"\nOutputs:")
    for path in [ARC_SCORES_PATH, MODES_PLOT_PATH,
                 SPACE_PLOT_PATH, OVERLAY_PLOT_PATH]:
        exists = "✓" if os.path.exists(path) else "✗"
        print(f"  {exists} {path}")

    print(f"""
Next steps:
  1. Open arc_modes.png — compare Mode 1 and Mode 2 shapes to
     Reagan's six arcs. Do they match rise/fall and fall-rise/rise-fall?

  2. Open arc_space.png — are Group A and B sets in different
     quadrants? That's your structural arc evidence.

  3. Open arc_overlay.png — does Group A show more shape consistency
     (similar arcs) while Group B varies widely?

  4. Cross-reference with Hurst from 03_hurst.ipynb:
       High Hurst + Icarus arc  = persistent build to peak. Strong narrative.
       High Hurst + flat arc    = persistent but directionless.
       Low Hurst  + any arc     = shape is coincidental, not sustained.
""")


if __name__ == "__main__":
    main()
