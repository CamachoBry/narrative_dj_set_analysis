"""
rqa_analysis.py
DJ Narrative Study — Recurrence Quantification Analysis (RQA)

Reads from: data/features/all_curves.csv  (produced by extract_all.py)
Writes to:  data/features/rqa_results.csv
            data/features/rqa_recurrence_plots.png
            data/features/rqa_comparison.png

Run:
    python rqa_analysis.py

What this file does:
    1. Time-delay embeds the energy and brightness curves for every set
    2. Builds a recurrence matrix for each (does the set return to a
       state it has been in before?)
    3. Computes RR, DET, LAM, and Lmax for each set and curve
    4. Plots example recurrence plots so you can see the structure visually
    5. Compares Group A vs Group B on each RQA metric

What RQA measures that Hurst and SVD arc shape do not:
    Hurst tells you whether a curve trends persistently over time.
    Arc shape (SVD) tells you the curve's global trajectory (rise/fall/dome).
    RQA tells you whether the curve returns to states it has visited before,
    and whether those returns are structured (following the same trajectory
    twice) rather than incidental.

    This is your direct test of the "callback" hypothesis: does a narrative
    DJ deliberately revisit earlier energy or textural territory later in
    the set, in a way a regular set does not?

Key metrics:
    RR   (Recurrence Rate)   — % of all point-pairs that are "close" to
                                each other. How often does the set revisit
                                any previous state, period.
    DET  (Determinism)       — % of recurrences that fall on diagonal
                                lines (length >= 2) rather than being
                                isolated points. High DET = the set
                                follows the same trajectory it followed
                                before, not just a coincidental return
                                to a similar level.
    LAM  (Laminarity)        — % of recurrences that fall on vertical
                                lines (length >= 2). High LAM = the set
                                dwells in a state for a while before
                                moving on — deliberate patience rather
                                than constant motion.
    Lmax (Longest diagonal)  — the longest uninterrupted deterministic
                                run found. A large Lmax means at least
                                one long stretch of the set was followed
                                by an almost identical stretch elsewhere —
                                a strong, specific callback.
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

ALL_CURVES_PATH  = "data/features/all_curves.csv"
RQA_RESULTS_PATH = "data/features/rqa_results.csv"
RECURRENCE_PLOT_PATH = "data/features/rqa_recurrence_plots.png"
COMPARISON_PATH  = "data/features/rqa_comparison.png"

# Curves to run RQA on
CURVE_COLS = {
    "energy":     "energy_db",
    "brightness": "brightness_hz",
}

# Embedding parameters
# Embedding dimension: how many consecutive windows form one "state"
# Delay: how many windows apart each embedded coordinate is
# These defaults (dim=3, delay=1) are conservative choices appropriate
# for short, noisy series like ours (~150-250 windows per set).
EMBED_DIM   = 3
EMBED_DELAY = 1

# Recurrence threshold — expressed as a fraction of the mean pairwise
# distance in the embedded space. A recurrence is declared whenever two
# points are closer than this threshold.
# 0.10 (10%) is a common starting point that yields RR in the 5-15% range
# for typical real-world signals — dense enough to see structure, sparse
# enough that the plot isn't just solid black.
THRESHOLD_FRACTION = 0.12

# Minimum diagonal/vertical line length to count as "deterministic" /
# "laminar" rather than a coincidental single-point recurrence.
MIN_LINE_LENGTH = 2

COLORS = {"A": "#8B3A3A", "B": "#4A6741"}
LABELS = {"A": "Group A — Narrative", "B": "Group B — Regular"}


# ─────────────────────────────────────────────────────────────────
# STEP 1 — TIME-DELAY EMBEDDING
# ─────────────────────────────────────────────────────────────────

def embed_series(series: np.ndarray, dim: int = EMBED_DIM,
                  delay: int = EMBED_DELAY) -> np.ndarray:
    """
    Time-delay embed a 1D series into a (dim)-dimensional state space.

    Why embed at all?
    A single energy value doesn't tell you much about "the state" of
    a set at that moment — but a short window of consecutive values
    (this value, the one before, the one before that) captures the
    local trajectory: is energy rising, falling, holding steady?
    RQA looks for recurrence in this embedded trajectory space, not
    in the raw values, because two moments can have the same energy
    level but be heading in completely different directions.

    Parameters
    ----------
    series : 1D array of raw values (energy_db or brightness_hz)
    dim    : embedding dimension — how many consecutive points per state
    delay  : spacing between points used to build each state vector

    Returns
    -------
    embedded : 2D array, shape (n_states, dim)
    """
    n = len(series)
    n_states = n - (dim - 1) * delay
    if n_states <= 0:
        raise ValueError(
            f"Series too short to embed (N={n}, need > {(dim-1)*delay})"
        )

    embedded = np.zeros((n_states, dim))
    for i in range(dim):
        embedded[:, i] = series[i * delay : i * delay + n_states]

    return embedded


# ─────────────────────────────────────────────────────────────────
# STEP 2 — RECURRENCE MATRIX
# ─────────────────────────────────────────────────────────────────

def build_recurrence_matrix(embedded: np.ndarray,
                             threshold_fraction: float = THRESHOLD_FRACTION) -> tuple:
    """
    Build a binary recurrence matrix from an embedded trajectory.

    R[i, j] = 1 if state i and state j are "close" (within threshold),
    else 0. This is the core data structure RQA metrics are computed from.

    The threshold is set relative to the mean pairwise distance in the
    embedded space, so it adapts automatically to each set's own scale
    (a quiet ambient set and a loud peak-time set both get a sensible
    threshold, rather than one fixed number that works for neither).

    Returns
    -------
    R         : binary recurrence matrix, shape (n_states, n_states)
    threshold : the actual distance threshold used (for diagnostics)
    """
    distances = squareform(pdist(embedded, metric="euclidean"))
    threshold = threshold_fraction * distances.mean()

    R = (distances <= threshold).astype(int)
    return R, threshold


# ─────────────────────────────────────────────────────────────────
# STEP 3 — RQA METRICS
# ─────────────────────────────────────────────────────────────────

def compute_rqa_metrics(R: np.ndarray, min_line: int = MIN_LINE_LENGTH) -> dict:
    """
    Compute the four core RQA metrics from a recurrence matrix.

    RR   : recurrence rate — fraction of all points that recur
           (excluding the main diagonal, which is always 100% self-recurrent
           and carries no information)
    DET  : determinism — fraction of recurrence points that form
           diagonal line structures of length >= min_line
    LAM  : laminarity — fraction of recurrence points that form
           vertical line structures of length >= min_line
    Lmax : length of the longest diagonal line found (excluding the
           main diagonal)

    How diagonal lines are found:
    A diagonal line of length L at diagonal offset k means R[i, i+k] = 1
    for L consecutive values of i. This happens when the trajectory at
    time i and the trajectory at time i+k evolve identically for L steps —
    i.e., the set repeats a stretch of its own history starting k windows
    later. That repeated stretch is a callback.

    How vertical lines are found:
    A vertical line at column j means R[i, j] = 1 for a consecutive run
    of i values — the state at time j recurs repeatedly nearby in time,
    meaning the trajectory is "stuck" near that state for a while
    (dwelling, not moving on).
    """
    n = R.shape[0]

    # Exclude the main diagonal (self-recurrence, i == j) — always 1,
    # carries no information about repeated structure
    R_off = R.copy()
    np.fill_diagonal(R_off, 0)

    total_points = n * n - n  # exclude diagonal
    n_recurrent = R_off.sum()
    RR = n_recurrent / total_points if total_points > 0 else 0.0

    # ── Diagonal line lengths (for DET and Lmax) ─────────────────
    diag_lengths = []
    for k in range(1, n):  # only upper triangle offsets — matrix is symmetric
        diagonal = np.diagonal(R_off, offset=k)
        diag_lengths.extend(_run_lengths(diagonal))

    diag_lengths = np.array(diag_lengths)
    det_lengths  = diag_lengths[diag_lengths >= min_line]

    points_on_diag_lines = det_lengths.sum()
    DET  = points_on_diag_lines / n_recurrent if n_recurrent > 0 else 0.0
    Lmax = int(diag_lengths.max()) if len(diag_lengths) > 0 else 0

    # ── Vertical line lengths (for LAM) ──────────────────────────
    vert_lengths = []
    for col in range(n):
        column = R_off[:, col]
        vert_lengths.extend(_run_lengths(column))

    vert_lengths = np.array(vert_lengths)
    lam_lengths  = vert_lengths[vert_lengths >= min_line]

    points_on_vert_lines = lam_lengths.sum()
    LAM = points_on_vert_lines / n_recurrent if n_recurrent > 0 else 0.0

    return {
        "RR":   round(float(RR), 4),
        "DET":  round(float(DET), 4),
        "LAM":  round(float(LAM), 4),
        "Lmax": Lmax,
    }


def _run_lengths(binary_array: np.ndarray) -> list:
    """
    Given a 1D binary array, return the lengths of all consecutive
    runs of 1s. E.g. [0,1,1,1,0,0,1,1,0] -> [3, 2]

    Used to find diagonal and vertical line lengths in the recurrence
    matrix — a "line" is just a run of consecutive 1s along a diagonal
    or column.
    """
    if len(binary_array) == 0:
        return []

    # Pad with zeros to catch runs touching the edges
    padded = np.concatenate([[0], binary_array, [0]])
    diffs  = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends   = np.where(diffs == -1)[0]
    return list(ends - starts)


# ─────────────────────────────────────────────────────────────────
# STEP 4 — RUN ON ALL SETS AND CURVES
# ─────────────────────────────────────────────────────────────────

def compute_all_rqa(df: pd.DataFrame) -> tuple:
    """
    Run the full RQA pipeline (embed -> recurrence matrix -> metrics)
    for every set on every configured curve.

    Returns
    -------
    results    : DataFrame, one row per set, RQA metrics per curve
    plot_store : dict of {set_id: {curve_name: R matrix}} for a handful
                 of sets, used to render example recurrence plots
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

    for _, meta in sets.iterrows():
        set_id = meta["set_id"]
        group  = meta["group"]
        dj     = meta["dj"]
        sdf    = df[df["set_id"] == set_id]

        row = {"set_id": set_id, "group": group, "dj": dj,
               "n_windows": len(sdf)}

        print(f"\n  {set_id} ({group}) — {dj}  [{len(sdf)} windows]")

        plot_store[set_id] = {"group": group, "dj": dj}

        for curve_name, col in CURVE_COLS.items():
            if col not in sdf.columns:
                print(f"    ⚠️  '{col}' not in data — skipping")
                continue

            values = sdf[col].values

            try:
                embedded       = embed_series(values)
                R, threshold   = build_recurrence_matrix(embedded)
                metrics        = compute_rqa_metrics(R)

                row[f"rr_{curve_name}"]   = metrics["RR"]
                row[f"det_{curve_name}"]  = metrics["DET"]
                row[f"lam_{curve_name}"]  = metrics["LAM"]
                row[f"lmax_{curve_name}"] = metrics["Lmax"]

                print(f"    {curve_name:12s}  RR={metrics['RR']:.3f}  "
                      f"DET={metrics['DET']:.3f}  LAM={metrics['LAM']:.3f}  "
                      f"Lmax={metrics['Lmax']}")

                plot_store[set_id][curve_name] = R

            except Exception as e:
                print(f"    ✗ {curve_name}: {e}")
                row[f"rr_{curve_name}"]   = np.nan
                row[f"det_{curve_name}"]  = np.nan
                row[f"lam_{curve_name}"]  = np.nan
                row[f"lmax_{curve_name}"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows), plot_store


# ─────────────────────────────────────────────────────────────────
# STEP 5 — STATISTICAL COMPARISON
# ─────────────────────────────────────────────────────────────────

def compare_groups(results: pd.DataFrame) -> None:
    """
    Mann-Whitney U test comparing Group A vs Group B on each RQA metric,
    for both curves.

    DET is the metric most directly tied to the callback hypothesis —
    if narrative sets have significantly higher DET, that means their
    recurrences are more likely to be extended, trajectory-following
    repeats rather than one-off coincidental returns to a similar value.

    LAM tests a related but distinct idea — dwelling. High LAM means
    the set holds in a state for a while before moving, which could
    reflect deliberate patience (holding a groove) rather than
    constant, restless movement.
    """
    a = results[results["group"] == "A"]
    b = results[results["group"] == "B"]

    print("\n" + "=" * 55)
    print("  GROUP COMPARISON — RQA Metrics")
    print("=" * 55)
    print(f"  Group A (narrative): n = {len(a)}")
    print(f"  Group B (regular):   n = {len(b)}")

    if len(a) < 3 or len(b) < 3:
        print("\n  ⚠️  Need at least 3 sets per group for Mann-Whitney.")
        return

    for curve_name in CURVE_COLS:
        print(f"\n  {'─' * 45}")
        print(f"  {curve_name.upper()}")
        print(f"  {'─' * 45}")

        for metric in ["rr", "det", "lam", "lmax"]:
            col = f"{metric}_{curve_name}"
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

            print(f"\n    {metric.upper()}:")
            print(f"      Group A  mean={a_vals.mean():.3f}  "
                  f"median={np.median(a_vals):.3f}")
            print(f"      Group B  mean={b_vals.mean():.3f}  "
                  f"median={np.median(b_vals):.3f}")
            print(f"      U={U:.1f}  p={p:.4f}  "
                  f"effect r={effect_r:.3f} ({effect_label})")

            if p < 0.05:
                direction = "higher" if a_vals.mean() > b_vals.mean() else "lower"
                print(f"      ✓ Significant — narrative sets have "
                      f"{direction} {metric.upper()}")
            else:
                note = "likely underpowered" if n1 < 10 else "no effect detected"
                print(f"      ✗ Not significant ({note})")


# ─────────────────────────────────────────────────────────────────
# STEP 6 — PLOTS
# ─────────────────────────────────────────────────────────────────

def plot_example_recurrence_plots(plot_store: dict, results: pd.DataFrame,
                                   curve_name: str = "energy",
                                   n_examples: int = 4) -> None:
    """
    Show actual recurrence plots for a handful of sets — a mix of
    Group A and Group B — so you can visually see what DET and LAM
    are picking up on. Each panel is annotated with its own RR, DET,
    LAM, and Lmax scores so you can connect the visual pattern to the
    numbers directly, without cross-referencing the CSV.

    How to read a recurrence plot:
        - Each axis is time (window index) through the set
        - A dot at (i, j) means the set was in a similar state at
          both time i and time j
        - The solid diagonal line (bottom-left to top-right) is
          always present — every moment recurs with itself
        - Diagonal lines PARALLEL to the main diagonal = the set
          repeated a whole stretch of its trajectory starting at a
          later point. Longer parallel lines = longer callbacks.
        - Vertical/horizontal streaks = the set held in one state
          for an extended period (laminar behavior)
        - A plot with only the main diagonal and scattered dots
          (no parallel lines) = little deterministic structure —
          close to a random walk in recurrence terms

    How to connect the visual to the annotated scores:
        - Lots of scattered single dots, low DET   -> RR may be
          moderate but DET will be low (recurrences aren't lasting)
        - Visible parallel diagonal streaks, high DET -> the number
          confirms what your eye is seeing: sustained callbacks
        - Thick vertical/horizontal bands, high LAM -> the set is
          dwelling in a state, visible as bands rather than lines
        - Lmax tells you the single longest callback found, in
          windows (multiply by WINDOW_SEC/60 for minutes)
    """
    # Pick a balanced sample: half Group A, half Group B, sets that
    # actually have this curve's matrix computed
    available = [
        sid for sid, store in plot_store.items()
        if curve_name in store
    ]
    a_ids = [sid for sid in available if plot_store[sid]["group"] == "A"]
    b_ids = [sid for sid in available if plot_store[sid]["group"] == "B"]

    n_each = n_examples // 2
    sample_ids = a_ids[:n_each] + b_ids[:n_each]

    if len(sample_ids) == 0:
        print(f"  ⚠️  No recurrence matrices available for {curve_name}")
        return

    # Look up each set's metrics from the results DataFrame
    results_indexed = results.set_index("set_id")

    # ncols = min(3, len(sample_ids))
    # nrows = int(np.ceil(len(sample_ids) / ncols))
    nrows = 1
    ncols = 4

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 4.8, nrows * 5.2),
                              facecolor="#0f0f0f")
    fig.suptitle(
        f"Recurrence Plots — {curve_name.title()} Curve\n"
        "Parallel diagonal lines = callbacks. Vertical streaks = dwelling.",
        fontsize=12, fontweight="bold", color="#e8e0d4"
    )

    axes_flat = np.array(axes).flat if len(sample_ids) > 1 else [axes]

    for ax, set_id in zip(axes_flat, sample_ids):
        R     = plot_store[set_id][curve_name]
        group = plot_store[set_id]["group"]
        dj    = plot_store[set_id]["dj"]

        ax.set_facecolor("#0a0a0a")
        cmap = "Reds" if group == "A" else "Greens"
        ax.imshow(R, cmap=cmap, origin="lower", interpolation="none")
        ax.set_title(f"{set_id} ({group}) — {dj}",
                     fontsize=9, color="#e8e0d4")
        ax.set_xlabel("Window index", fontsize=8, color="#888")
        ax.set_ylabel("Window index", fontsize=8, color="#888")
        ax.tick_params(colors="#555", labelsize=7)

        # ── Annotate with this set's actual RQA scores ────────────
        rr   = results_indexed.loc[set_id, f"rr_{curve_name}"]
        det  = results_indexed.loc[set_id, f"det_{curve_name}"]
        lam  = results_indexed.loc[set_id, f"lam_{curve_name}"]
        lmax = results_indexed.loc[set_id, f"lmax_{curve_name}"]

        score_text = (
            f"RR   {rr:.3f}\n"
            f"DET  {det:.3f}\n"
            f"LAM  {lam:.3f}\n"
            f"Lmax {int(lmax)}"
        )

        # Text box in the lower-right corner of each panel, over the
        # recurrence matrix. Placed in axes-fraction coordinates so
        # it lands consistently regardless of each set's window count.
        ax.text(
            0.97, 0.03, score_text,
            transform=ax.transAxes,
            fontsize=8, fontfamily="monospace",
            color="#ffffff", ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor="#000000", alpha=0.65,
                      edgecolor=COLORS[group], linewidth=1.2)
        )

    for ax in list(axes_flat)[len(sample_ids):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(RECURRENCE_PLOT_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ Recurrence plots → {RECURRENCE_PLOT_PATH}")


def plot_comparison(results: pd.DataFrame) -> None:
    """
    Grid of comparison plots: rows = curves (energy, brightness),
    columns = metrics (RR, DET, LAM, Lmax).
    Each panel: individual points + boxplot, split by group.
    """
    metrics = ["rr", "det", "lam", "lmax"]
    metric_labels = {
        "rr":   "Recurrence Rate (RR)",
        "det":  "Determinism (DET)",
        "lam":  "Laminarity (LAM)",
        "lmax": "Longest Diagonal (Lmax)",
    }

    n_curves  = len(CURVE_COLS)
    n_metrics = len(metrics)

    fig = plt.figure(figsize=(4.2 * n_metrics, 4.2 * n_curves),
                      facecolor="#0f0f0f")
    fig.suptitle(
        "RQA Metrics by Group\n"
        "Higher DET = more structured callbacks  |  Higher LAM = more dwelling",
        fontsize=12, fontweight="bold", color="#e8e0d4"
    )

    gs = gridspec.GridSpec(n_curves, n_metrics, figure=fig,
                            wspace=0.4, hspace=0.5)

    for row_idx, curve_name in enumerate(CURVE_COLS):
        for col_idx, metric in enumerate(metrics):
            col = f"{metric}_{curve_name}"
            if col not in results.columns:
                continue

            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.set_facecolor("#111111")

            a_vals = results[results["group"] == "A"][col].dropna().values
            b_vals = results[results["group"] == "B"][col].dropna().values

            for vals, group, xpos in [(a_vals, "A", 0), (b_vals, "B", 1)]:
                if len(vals) == 0:
                    continue
                jitter = np.random.uniform(-0.06, 0.06, len(vals))
                ax.scatter(
                    np.full(len(vals), xpos) + jitter, vals,
                    color=COLORS[group], s=45, alpha=0.85, zorder=4
                )
                ax.hlines(vals.mean(), xpos - 0.18, xpos + 0.18,
                          color=COLORS[group], linewidth=2, zorder=5)

            bp = ax.boxplot(
                [a_vals, b_vals], positions=[0, 1], widths=0.3,
                patch_artist=True,
                medianprops=dict(color="#ffffff", linewidth=1.2),
                whiskerprops=dict(color="#555"),
                capprops=dict(color="#555"),
                flierprops=dict(marker="o", color="#555", markersize=2),
            )
            for patch, group in zip(bp["boxes"], ["A", "B"]):
                patch.set_facecolor(COLORS[group])
                patch.set_alpha(0.2)

            ax.set_xticks([0, 1])
            ax.set_xticklabels(["A", "B"], fontsize=8, color="#888")
            ax.set_title(
                f"{curve_name.title()} — {metric_labels[metric]}",
                fontsize=9, color="#e8e0d4"
            )
            ax.tick_params(colors="#555", labelsize=7)
            ax.grid(axis="y", alpha=0.1, color="#ffffff")
            for spine in ax.spines.values():
                spine.set_edgecolor("#2a2a2a")

    plt.tight_layout()
    plt.savefig(COMPARISON_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ Comparison plot → {COMPARISON_PATH}")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

# Optional: exclude sets with unreliable DFA fits from earlier analysis
# Set to [] to include all sets
EXCLUDE_SETS = []   # e.g. ['A01', 'A03', 'B08']


def main():
    print("DJ Narrative Study — RQA Analysis")
    print(f"Input:  {ALL_CURVES_PATH}")
    print(f"Output: data/features/rqa_*.csv + *.png\n")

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
    print(f"Embedding: dim={EMBED_DIM}, delay={EMBED_DELAY}, "
          f"threshold={THRESHOLD_FRACTION:.0%} of mean distance")

    # Step 1 — Run RQA on all sets and curves
    print("\nStep 1 — Computing RQA metrics...")
    results, plot_store = compute_all_rqa(df)

    # Step 2 — Statistical comparison
    compare_groups(results)

    # Step 3 — Save results
    results.to_csv(RQA_RESULTS_PATH, index=False)
    print(f"\n  ✓ Results saved → {RQA_RESULTS_PATH}")

    # Step 4 — Plots
    print("\nStep 2 — Generating plots...")
    plot_example_recurrence_plots(plot_store, results, curve_name="energy")
    plot_comparison(results)

    # Summary
    print("\n" + "=" * 55)
    print("  COMPLETE")
    print("=" * 55)
    for path in [RQA_RESULTS_PATH, RECURRENCE_PLOT_PATH, COMPARISON_PATH]:
        mark = "✓" if os.path.exists(path) else "✗"
        print(f"  {mark} {path}")

    print(f"""
Reading the outputs:
  rqa_recurrence_plots.png — visually inspect: do narrative sets (red)
    show more parallel diagonal lines (callbacks) than regular sets (green)?

  rqa_comparison.png — statistical comparison across all four metrics,
    both curves. DET is the most direct test of your callback hypothesis.

Next step:
  Merge with hurst_results.csv and arc_scores.csv on set_id to build
  the full structural picture per set — persistence + shape + callbacks.
""")


if __name__ == "__main__":
    main()
