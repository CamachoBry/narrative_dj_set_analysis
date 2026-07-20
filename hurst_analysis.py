"""
hurst_analysis.py
DJ Narrative Study — Hurst Exponent Analysis via DFA

Reads from: data/features/all_curves.csv  (produced by extract_all.py)
Writes to:  data/features/hurst_results.csv
            data/features/hurst_comparison.png
            data/features/hurst_dfa_diagnostic.png
            data/features/hurst_energy_control.png

Run:
    python hurst_analysis.py

What this file does:
    1. Computes the Hurst exponent via DFA on all three curves
       (energy, brightness, harmonic tension) for every set
    2. Plots DFA diagnostics so you can verify the fit quality
    3. Compares Group A vs Group B distributions on all three curves
    4. Controls for mean energy — tests whether Hurst differences
       survive after removing the effect of average loudness
    5. Cross-references with arc scores if arc_analysis.py has been run

The Hurst exponent measures long-range memory in a time series:
    H > 0.5  persistent — the signal trends intentionally
    H = 0.5  random walk — each moment is independent
    H < 0.5  anti-persistent — the signal constantly mean-reverts

Narrative hypothesis:
    Narrative sets (Group A) will have H > 0.6 on energy.
    Regular sets (Group B) will have H closer to 0.5.
    This difference will survive controlling for mean energy level.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.stats import mannwhitneyu, spearmanr

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# EXCLUDE LIST — sets with unreliable DFA fits
# Set to [] to include all sets
# ─────────────────────────────────────────────
EXCLUDE_SETS = ['A01', 'A03', 'B08']   # R² < 0.90 on energy DFA

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

ALL_CURVES_PATH   = "data/features/all_curves.csv"
ARC_SCORES_PATH   = "data/features/arc_scores.csv"      # optional crossref
HURST_RESULTS_PATH = "data/features/hurst_results.csv"
COMPARISON_PATH   = "data/features/hurst_comparison.png"
DIAGNOSTIC_PATH   = "data/features/hurst_dfa_diagnostic.png"
CONTROL_PATH      = "data/features/hurst_energy_control.png"

# Minimum number of windows a set needs for reliable DFA
MIN_WINDOWS = 16

# DFA box size range — expressed as fractions of series length
# min_box: smallest box (too small = noisy estimate)
# max_box: largest box (too large = too few segments to average)
MIN_BOX_FRACTION = 0.05   # smallest box = 5% of series length
MAX_BOX_FRACTION = 0.25   # largest box = 25% of series length
N_SCALES = 20             # number of box sizes to test

COLORS = {"A": "#8B3A3A", "B": "#4A6741"}
LABELS = {"A": "Group A — Narrative", "B": "Group B — Regular"}

# The three curves to run Hurst on
CURVE_COLS = {
    "energy":    "energy_db",
    "brightness": "brightness_hz",
    "tension":   "tension_steps",
}


# ─────────────────────────────────────────────────────────────────
# STEP 1 — DFA IMPLEMENTATION
# ─────────────────────────────────────────────────────────────────

def hurst_dfa(series: np.ndarray) -> tuple:
    """
    Compute the Hurst exponent via Detrended Fluctuation Analysis.

    How DFA works:
        1. Integrate the series into a profile (cumulative sum)
        2. Divide the profile into non-overlapping boxes of size s
        3. In each box, fit and remove a linear trend
        4. Measure the RMS fluctuation remaining after detrending
        5. Repeat for many box sizes s
        6. Plot log(fluctuation) vs log(s) — the slope is H

    Why DFA instead of autocorrelation?
        DJ set energy curves are non-stationary — they have trends
        and varying means. Autocorrelation assumes stationarity and
        breaks down on these signals. DFA handles non-stationarity
        by locally detrending within each box.

    Parameters
    ----------
    series : 1D numpy array, one value per 30-second window

    Returns
    -------
    H           : float — Hurst exponent
    diagnostics : dict  — log_scales, log_fluct, r_squared, valid_scales
    """
    series = np.asarray(series, dtype=float)
    N = len(series)

    if N < MIN_WINDOWS:
        raise ValueError(
            f"Series too short for DFA (N={N}, need >= {MIN_WINDOWS})"
        )

    # Step 1 — Integrate: build the profile
    # Subtracting the mean centers the series before cumulative sum
    profile = np.cumsum(series - series.mean())

    # Step 2 — Generate box sizes on a log scale
    min_box = max(4, int(N * MIN_BOX_FRACTION))
    max_box = int(N * MAX_BOX_FRACTION)
    scales  = np.unique(
        np.round(
            np.logspace(np.log10(min_box), np.log10(max_box), N_SCALES)
        ).astype(int)
    )

    fluctuations  = []
    valid_scales  = []

    for s in scales:
        n_segments = N // s
        if n_segments < 2:
            continue

        F_sq = []
        for seg_idx in range(n_segments):
            segment = profile[seg_idx * s : (seg_idx + 1) * s]
            x       = np.arange(s)

            # Step 3 — Detrend: fit and remove linear trend in each box
            coeffs  = np.polyfit(x, segment, deg=1)
            trend   = np.polyval(coeffs, x)
            resid   = segment - trend

            # Step 4 — Fluctuation: RMS of detrended segment
            F_sq.append(np.mean(resid ** 2))

        fluctuations.append(np.sqrt(np.mean(F_sq)))
        valid_scales.append(s)

    if len(valid_scales) < 3:
        raise ValueError("Not enough valid scales for DFA fit")

    # Step 5 — Fit slope in log-log space
    log_s = np.log10(valid_scales)
    log_f = np.log10(fluctuations)
    H, intercept, r_value, _, _ = stats.linregress(log_s, log_f)

    diagnostics = {
        "log_scales":   log_s,
        "log_fluct":    log_f,
        "intercept":    intercept,
        "r_squared":    r_value ** 2,
        "valid_scales": valid_scales,
        "fluctuations": fluctuations,
    }

    return float(H), diagnostics


# ─────────────────────────────────────────────────────────────────
# STEP 2 — RUN ON ALL SETS AND CURVES
# ─────────────────────────────────────────────────────────────────

def compute_all_hurst(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Hurst exponent for every set on all three curves.

    Returns a DataFrame with one row per set containing:
        - H for energy, brightness, and tension
        - DFA R² for each (fit quality)
        - Mean and std of each raw curve (for energy control later)
    """
    sets = (
        df.groupby("set_id")[["group", "dj"]]
        .first()
        .reset_index()
        .sort_values(["group", "set_id"])
        .reset_index(drop=True)
    )

    rows      = []
    diag_store = {}   # save diagnostics for the energy curve plot

    for _, meta in sets.iterrows():
        set_id = meta["set_id"]
        group  = meta["group"]
        dj     = meta["dj"]
        sdf    = df[df["set_id"] == set_id]

        row = {
            "set_id": set_id,
            "group":  group,
            "dj":     dj,
            "n_windows": len(sdf),
            "duration_min": round(sdf["time_min"].max(), 1),
        }

        print(f"\n  {set_id} ({group}) — {dj}  [{len(sdf)} windows]")

        for curve_name, col in CURVE_COLS.items():
            if col not in sdf.columns:
                print(f"    ⚠️  '{col}' not in data — skipping")
                row[f"hurst_{curve_name}"]  = np.nan
                row[f"dfa_r2_{curve_name}"] = np.nan
                continue

            values = sdf[col].values

            # Summary stats for energy control
            row[f"mean_{curve_name}"] = round(float(np.mean(values)), 3)
            row[f"std_{curve_name}"]  = round(float(np.std(values)),  3)

            try:
                H, diag = hurst_dfa(values)
                row[f"hurst_{curve_name}"]  = round(H, 4)
                row[f"dfa_r2_{curve_name}"] = round(diag["r_squared"], 4)

                # Store energy diagnostics for the diagnostic plot
                if curve_name == "energy":
                    diag_store[set_id] = {
                        "group":  group,
                        "dj":     dj,
                        "H":      H,
                        "r2":     diag["r_squared"],
                        "diag":   diag,
                        "values": values,
                        "time":   sdf["time_min"].values,
                    }

                quality = "✓" if diag["r_squared"] >= 0.90 else "⚠️ "
                print(f"    {quality} {curve_name:12s}  "
                      f"H = {H:.3f}   R² = {diag['r_squared']:.3f}")

            except Exception as e:
                print(f"    ✗ {curve_name}: {e}")
                row[f"hurst_{curve_name}"]  = np.nan
                row[f"dfa_r2_{curve_name}"] = np.nan

        rows.append(row)

    results = pd.DataFrame(rows)

    # Flag low-quality DFA fits
    for curve_name in CURVE_COLS:
        col = f"dfa_r2_{curve_name}"
        if col in results.columns:
            n_low = (results[col] < 0.90).sum()
            if n_low > 0:
                print(f"\n  ⚠️  {n_low} sets with R² < 0.90 on {curve_name} "
                      f"— Hurst estimates may be unreliable for those sets")

    return results, diag_store


# ─────────────────────────────────────────────────────────────────
# STEP 3 — STATISTICAL COMPARISON
# ─────────────────────────────────────────────────────────────────

def compare_groups(results: pd.DataFrame) -> None:
    """
    Mann-Whitney U test comparing Group A vs Group B Hurst values
    on each of the three curves.

    Reports:
        - Group means and medians
        - U statistic and p-value
        - Effect size r (rank-biserial correlation)
        - Plain-language interpretation
    """
    a = results[results["group"] == "A"]
    b = results[results["group"] == "B"]

    print("\n" + "=" * 55)
    print("  GROUP COMPARISON — Hurst Exponents")
    print("=" * 55)
    print(f"  Group A (narrative): n = {len(a)}")
    print(f"  Group B (regular):   n = {len(b)}")

    if len(a) < 3 or len(b) < 3:
        print("\n  ⚠️  Need at least 3 sets per group for Mann-Whitney.")
        return

    for curve_name in CURVE_COLS:
        col = f"hurst_{curve_name}"
        if col not in results.columns:
            continue

        a_vals = a[col].dropna().values
        b_vals = b[col].dropna().values

        if len(a_vals) < 2 or len(b_vals) < 2:
            print(f"\n  {curve_name}: insufficient valid values")
            continue

        U, p    = mannwhitneyu(a_vals, b_vals, alternative="two-sided")
        n1, n2  = len(a_vals), len(b_vals)
        effect_r = 1 - (2 * U) / (n1 * n2)
        effect_label = (
            "large"  if abs(effect_r) >= 0.5 else
            "medium" if abs(effect_r) >= 0.3 else
            "small"
        )

        print(f"\n  {curve_name.upper()} Hurst:")
        print(f"    Group A  mean={a_vals.mean():.3f}  "
              f"median={np.median(a_vals):.3f}")
        print(f"    Group B  mean={b_vals.mean():.3f}  "
              f"median={np.median(b_vals):.3f}")
        print(f"    U={U:.1f}  p={p:.4f}  "
              f"effect r={effect_r:.3f} ({effect_label})")

        if p < 0.05:
            direction = "higher" if a_vals.mean() > b_vals.mean() else "lower"
            print(f"    ✓ Significant — narrative sets have {direction} "
                  f"{curve_name} Hurst")
        else:
            note = "likely underpowered" if n1 < 10 else "no effect detected"
            print(f"    ✗ Not significant ({note})")


# ─────────────────────────────────────────────────────────────────
# STEP 4 — ENERGY CONTROL
# ─────────────────────────────────────────────────────────────────

def energy_control(results: pd.DataFrame) -> None:
    """
    Partial correlation: does the Hurst difference between groups
    survive after removing the effect of mean energy level?

    The skeptic's argument: narrative sets just play louder,
    and louder signals naturally show higher Hurst because
    signal-to-noise is better.

    We test this by:
        1. Residualizing both group membership and Hurst on mean energy
        2. Correlating the residuals

    If the partial correlation is still significant, the Hurst
    difference reflects genuine structural organization, not loudness.
    """
    print("\n" + "=" * 55)
    print("  ENERGY CONTROL — Partial Correlation")
    print("=" * 55)
    print("  Testing: does Hurst difference survive controlling")
    print("  for mean energy level?\n")

    group_binary = (results["group"] == "A").astype(float).values
    energy_vals  = results["mean_energy"].values

    for curve_name in CURVE_COLS:
        hurst_col = f"hurst_{curve_name}"
        if hurst_col not in results.columns:
            continue

        hurst_vals = results[hurst_col].values
        valid = ~np.isnan(hurst_vals)

        if valid.sum() < 4:
            print(f"  {curve_name}: too few valid values for partial correlation")
            continue

        g  = group_binary[valid]
        h  = hurst_vals[valid]
        e  = energy_vals[valid]

        # Raw correlation: group vs Hurst
        r_raw, p_raw = spearmanr(g, h)

        # Residualize group on energy
        slope, intercept, _, _, _ = stats.linregress(e, g)
        g_resid = g - (slope * e + intercept)

        # Residualize Hurst on energy
        slope, intercept, _, _, _ = stats.linregress(e, h)
        h_resid = h - (slope * e + intercept)

        # Correlate residuals
        r_partial, p_partial = spearmanr(g_resid, h_resid)

        print(f"  {curve_name.upper()}:")
        print(f"    Raw correlation      r = {r_raw:.3f}  p = {p_raw:.4f}")
        print(f"    Partial correlation  r = {r_partial:.3f}  p = {p_partial:.4f}")

        survived = abs(r_partial) >= abs(r_raw) * 0.6
        if survived and p_partial < 0.05:
            print(f"    ✓ Difference survives energy control — "
                  f"structural finding")
        elif survived and p_partial >= 0.05:
            print(f"    ~ Direction holds but not significant — "
                  f"likely underpowered")
        else:
            print(f"    ✗ Difference largely explained by energy level")
        print()


# ─────────────────────────────────────────────────────────────────
# STEP 5 — PLOTS
# ─────────────────────────────────────────────────────────────────

def plot_comparison(results: pd.DataFrame) -> None:
    """
    Three-column comparison plot — one column per curve.
    Each column shows: individual set values, boxplot, mean ± SD.
    """
    fig = plt.figure(figsize=(18, 6), facecolor="#0f0f0f")
    fig.suptitle(
        "Hurst Exponent by Group — All Three Curves\n"
        "H > 0.5 = persistent structure  |  H = 0.5 = random walk",
        fontsize=12, fontweight="bold", color="#e8e0d4"
    )

    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    curve_titles = {
        "energy":    "Energy (RMS)",
        "brightness": "Brightness (Centroid)",
        "tension":   "Harmonic Tension",
    }

    for col_idx, (curve_name, title) in enumerate(curve_titles.items()):
        hurst_col = f"hurst_{curve_name}"
        if hurst_col not in results.columns:
            continue

        ax = fig.add_subplot(gs[col_idx])
        ax.set_facecolor("#111111")

        a_vals = results[results["group"] == "A"][hurst_col].dropna().values
        b_vals = results[results["group"] == "B"][hurst_col].dropna().values

        # Individual points
        for vals, group, xpos in [(a_vals, "A", 0), (b_vals, "B", 1)]:
            jitter = np.random.uniform(-0.06, 0.06, len(vals))
            ax.scatter(
                np.full(len(vals), xpos) + jitter,
                vals,
                color=COLORS[group], s=70, alpha=0.85, zorder=4
            )
            # Mean line
            if len(vals) > 0:
                ax.hlines(
                    vals.mean(), xpos - 0.18, xpos + 0.18,
                    color=COLORS[group], linewidth=2.5, zorder=5
                )

        # Boxplot
        bp = ax.boxplot(
            [a_vals, b_vals],
            positions=[0, 1],
            widths=0.3,
            patch_artist=True,
            medianprops=dict(color="#ffffff", linewidth=1.5),
            whiskerprops=dict(color="#555"),
            capprops=dict(color="#555"),
            flierprops=dict(marker="o", color="#555", markersize=3),
        )
        for patch, group in zip(bp["boxes"], ["A", "B"]):
            patch.set_facecolor(COLORS[group])
            patch.set_alpha(0.25)

        # H = 0.5 reference line
        ax.axhline(0.5, color="#ffffff", linestyle="--",
                   alpha=0.25, linewidth=1, label="H = 0.5 (random walk)")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Group A\nNarrative", "Group B\nRegular"],
                           fontsize=9, color="#888")
        ax.set_ylabel("Hurst Exponent (H)", fontsize=9, color="#888")
        ax.set_title(title, fontsize=11, fontweight="bold", color="#e8e0d4")
        ax.tick_params(colors="#555")
        ax.grid(axis="y", alpha=0.12, color="#ffffff")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2a2a")

        # Annotate means
        for vals, group, xpos in [(a_vals, "A", 0), (b_vals, "B", 1)]:
            if len(vals) > 0:
                ax.text(
                    xpos, ax.get_ylim()[0] + 0.02,
                    f"mean\n{vals.mean():.3f}",
                    ha="center", fontsize=8,
                    color=COLORS[group], alpha=0.8
                )

        if col_idx == 0:
            ax.legend(fontsize=7.5, framealpha=0.2,
                      labelcolor="#aaa", facecolor="#1a1a1a",
                      edgecolor="#333")

    plt.savefig(COMPARISON_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ Comparison plot → {COMPARISON_PATH}")


def plot_dfa_diagnostics(diag_store: dict) -> None:
    """
    DFA log-log plots for every set on the energy curve.

    Each panel shows:
        - Dots: (log box size, log fluctuation) pairs
        - Line: the fitted slope — its gradient is H
        - Dashed: H = 0.5 reference (random walk slope)

    What to look for:
        - Points should fall on a straight line (high R²)
        - Steep slope (H > 0.5) = persistent structure
        - Shallow slope (H ≈ 0.5) = random walk
        - Poor linear fit (points curved) = signal is not fractal —
          treat the H estimate with caution
    """
    n = len(diag_store)
    if n == 0:
        return

    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 4, nrows * 3.5),
        facecolor="#0f0f0f"
    )
    fig.suptitle(
        "DFA Diagnostics — Energy Curve\n"
        "Each panel: log(box size) vs log(fluctuation). Slope = H.",
        fontsize=12, fontweight="bold", color="#e8e0d4"
    )

    axes_flat = np.array(axes).flat if n > 1 else [axes]

    for ax, (set_id, store) in zip(axes_flat, diag_store.items()):
        ax.set_facecolor("#111111")

        log_s = store["diag"]["log_scales"]
        log_f = store["diag"]["log_fluct"]
        H     = store["H"]
        r2    = store["r2"]
        group = store["group"]

        # Fitted line
        fit = np.polyfit(log_s, log_f, 1)
        fit_line = np.polyval(fit, log_s)

        # H = 0.5 reference line through the data centroid
        ref_line = 0.5 * (log_s - log_s.mean()) + log_f.mean()

        ax.scatter(log_s, log_f, color=COLORS[group],
                   s=35, zorder=4, alpha=0.9)
        ax.plot(log_s, fit_line, color=COLORS[group],
                linewidth=2, alpha=0.85,
                label=f"H = {H:.3f}")
        ax.plot(log_s, ref_line, color="#ffffff",
                linewidth=1, linestyle="--", alpha=0.2,
                label="H = 0.5")

        quality = "✓" if r2 >= 0.90 else "⚠️"
        ax.set_title(
            f"{set_id} ({group})  {quality}\n"
            f"H = {H:.3f}   R² = {r2:.3f}",
            fontsize=8.5, color="#e8e0d4"
        )
        ax.set_xlabel("log₁₀(box size)", fontsize=7.5, color="#888")
        ax.set_ylabel("log₁₀(fluctuation)", fontsize=7.5, color="#888")
        ax.tick_params(colors="#555", labelsize=7)
        ax.legend(fontsize=7, framealpha=0.15, labelcolor="#bbb",
                  facecolor="#1a1a1a", edgecolor="#333")
        ax.grid(alpha=0.1, color="#ffffff")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2a2a")

    # Hide unused axes
    for ax in list(axes_flat)[n:]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(DIAGNOSTIC_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ DFA diagnostics → {DIAGNOSTIC_PATH}")


def plot_energy_control(results: pd.DataFrame) -> None:
    """
    Two-panel plot for the energy control analysis.

    Left:  Hurst vs mean energy, colored by group.
           If the groups separate vertically (different Hurst at same
           energy level), the Hurst difference is structural.
           If they separate horizontally (different energy, similar Hurst),
           the difference might just be loudness.

    Right: Residual Hurst after removing the energy effect.
           If Group A still sits higher than Group B after residualization,
           the structural finding holds.
    """
    hurst_col  = "hurst_energy"
    energy_col = "mean_energy"

    if hurst_col not in results.columns:
        print("  ⚠️  No energy Hurst values — skipping energy control plot")
        return

    valid   = results.dropna(subset=[hurst_col, energy_col])
    h_vals  = valid[hurst_col].values
    e_vals  = valid[energy_col].values
    groups  = valid["group"].values

    # Compute residual Hurst (energy effect removed)
    slope, intercept, _, _, _ = stats.linregress(e_vals, h_vals)
    h_predicted = slope * e_vals + intercept
    h_residual  = h_vals - h_predicted
    valid = valid.copy()
    valid["hurst_residual"] = h_residual

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0f0f0f")
    fig.suptitle(
        "Energy Control — Does Hurst Difference Survive Controlling for Loudness?",
        fontsize=12, fontweight="bold", color="#e8e0d4"
    )

    # ── Left: Hurst vs Energy scatter ────────────────────────────
    ax = axes[0]
    ax.set_facecolor("#111111")

    for group in ["A", "B"]:
        gdf = valid[valid["group"] == group]
        ax.scatter(
            gdf[energy_col], gdf[hurst_col],
            color=COLORS[group], s=90, alpha=0.9,
            label=LABELS[group], zorder=4
        )
        for _, row in gdf.iterrows():
            ax.annotate(
                row["set_id"],
                (row[energy_col], row[hurst_col]),
                textcoords="offset points", xytext=(6, 4),
                fontsize=7.5, color=COLORS[group], alpha=0.8
            )

    # Overall trend line
    if len(e_vals) > 2:
        x_line = np.linspace(e_vals.min(), e_vals.max(), 50)
        ax.plot(x_line, slope * x_line + intercept,
                color="#ffffff", linewidth=1, alpha=0.15,
                linestyle="--", label="Overall trend")

    ax.axhline(0.5, color="#ffffff", linestyle=":",
               alpha=0.15, linewidth=1)
    ax.set_xlabel("Mean Energy (dB)", fontsize=10, color="#888")
    ax.set_ylabel("Hurst Exponent — Energy Curve", fontsize=10, color="#888")
    ax.set_title("Raw Hurst vs Mean Energy\n"
                 "Vertical separation = structural difference",
                 fontsize=10, color="#e8e0d4")
    ax.legend(fontsize=9, framealpha=0.2, labelcolor="#ccc",
              facecolor="#1a1a1a", edgecolor="#333")
    ax.tick_params(colors="#555")
    ax.grid(alpha=0.1, color="#ffffff")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a2a")

    # ── Right: Residual Hurst by group ───────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#111111")

    a_resid = valid[valid["group"] == "A"]["hurst_residual"].values
    b_resid = valid[valid["group"] == "B"]["hurst_residual"].values

    for resid_vals, group, xpos in [(a_resid, "A", 0), (b_resid, "B", 1)]:
        jitter = np.random.uniform(-0.06, 0.06, len(resid_vals))
        ax2.scatter(
            np.full(len(resid_vals), xpos) + jitter,
            resid_vals,
            color=COLORS[group], s=80, alpha=0.85, zorder=4
        )
        if len(resid_vals) > 0:
            ax2.hlines(
                resid_vals.mean(), xpos - 0.18, xpos + 0.18,
                color=COLORS[group], linewidth=2.5, zorder=5
            )
            ax2.text(
                xpos, min(a_resid.min(), b_resid.min()) - 0.01,
                f"mean\n{resid_vals.mean():+.3f}",
                ha="center", fontsize=8,
                color=COLORS[group], alpha=0.8
            )

    ax2.axhline(0, color="#ffffff", linestyle="--",
                alpha=0.2, linewidth=1, label="Zero residual")

    direction = "A still higher ✓" if a_resid.mean() > b_resid.mean() \
                else "B higher — hypothesis reversed ⚠️"

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Group A\nNarrative", "Group B\nRegular"],
                         fontsize=9, color="#888")
    ax2.set_ylabel("Hurst Residual (energy effect removed)",
                   fontsize=10, color="#888")
    ax2.set_title(f"Hurst After Energy Control\n{direction}",
                  fontsize=10, color="#e8e0d4")
    ax2.legend(fontsize=8, framealpha=0.2, labelcolor="#ccc",
               facecolor="#1a1a1a", edgecolor="#333")
    ax2.tick_params(colors="#555")
    ax2.grid(axis="y", alpha=0.1, color="#ffffff")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#2a2a2a")

    plt.tight_layout()
    plt.savefig(CONTROL_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ Energy control plot → {CONTROL_PATH}")


# ─────────────────────────────────────────────────────────────────
# OPTIONAL — CROSSREF WITH ARC SCORES
# ─────────────────────────────────────────────────────────────────

def crossref_arc(results: pd.DataFrame) -> None:
    """
    If arc_analysis.py has been run, merge arc scores with Hurst
    and print the combined picture per set.

    The combination tells the full structural story:
        High Hurst + Icarus arc  = persistent build to peak, then release
                                   → strong narrative signature
        High Hurst + flat arc    = persistent but no directional shape
                                   → journeyless but consistent
        Low Hurst  + Icarus arc  = arc shape present but not sustained
                                   → coincidental peak, not earned
        Low Hurst  + flat arc    = random walk, no story
    """
    if not os.path.exists(ARC_SCORES_PATH):
        return

    arcs = pd.read_csv(ARC_SCORES_PATH)
    merged = results.merge(
        arcs[["set_id", "arc_type", "mode_1", "mode_2", "mode_3"]],
        on="set_id", how="left"
    )

    print("\n" + "=" * 55)
    print("  CROSSREF — Hurst + Arc Shape per Set")
    print("=" * 55)

    cols = ["set_id", "group", "dj",
            "hurst_energy", "arc_type"]
    available = [c for c in cols if c in merged.columns]
    print(merged[available].to_string(index=False))

    # Flag the strongest narrative candidates
    h_median = merged["hurst_energy"].median()
    narrative_candidates = merged[
        (merged["hurst_energy"] > h_median) &
        (merged["arc_type"].str.contains("Icarus|Cinderella", na=False))
    ]

    if len(narrative_candidates) > 0:
        print(f"\n  Strongest narrative candidates "
              f"(high Hurst + dome/Icarus arc):")
        print(narrative_candidates[["set_id", "group", "dj",
                                     "hurst_energy", "arc_type"]]
              .to_string(index=False))


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    print("DJ Narrative Study — Hurst Analysis")
    print(f"Input:  {ALL_CURVES_PATH}")
    print(f"Output: data/features/hurst_*.csv + *.png\n")

    os.makedirs("data/features", exist_ok=True)

    if not os.path.exists(ALL_CURVES_PATH):
        print(f"✗ '{ALL_CURVES_PATH}' not found.")
        print("  Run extract_all.py first to generate the curves file.")
        return

    # Load data
    df = pd.read_csv(ALL_CURVES_PATH)
    n_sets  = df["set_id"].nunique()
    n_a     = df[df["group"] == "A"]["set_id"].nunique()
    n_b     = df[df["group"] == "B"]["set_id"].nunique()
    print(f"Loaded {n_sets} sets  (Group A: {n_a}  |  Group B: {n_b})")

    if EXCLUDE_SETS:
        before = df['set_id'].nunique()
        df = df[~df['set_id'].isin(EXCLUDE_SETS)]
        after = df['set_id'].nunique()
        print(f"Excluded {before - after} sets (low DFA reliability): {EXCLUDE_SETS}")

    # Step 1 — Compute Hurst on all sets and curves
    print("\nStep 1 — Computing Hurst exponents...")
    results, diag_store = compute_all_hurst(df)

    # Step 2 — Statistical comparison
    compare_groups(results)

    # Step 3 — Energy control
    energy_control(results)

    # Step 4 — Cross-reference with arc analysis (if available)
    crossref_arc(results)

    # Step 5 — Save results
    if EXCLUDE_SETS:
        HURST_RESULTS_PATH = "data/features/hurst_results_excl.csv"  # when testing exclusion
        COMPARISON_PATH     = "data/features/hurst_comparison_excl.png"
    
    results.to_csv(HURST_RESULTS_PATH, index=False)
    print(f"\n  ✓ Results saved → {HURST_RESULTS_PATH}")

    # Step 6 — Plots
    print("\nGenerating plots...")
    plot_comparison(results)
    plot_dfa_diagnostics(diag_store)
    plot_energy_control(results)

    # Summary
    print("\n" + "=" * 55)
    print("  COMPLETE")
    print("=" * 55)
    for path in [HURST_RESULTS_PATH, COMPARISON_PATH,
                 DIAGNOSTIC_PATH, CONTROL_PATH]:
        mark = "✓" if os.path.exists(path) else "✗"
        print(f"  {mark} {path}")

    print(f"""
Reading the outputs:
  hurst_comparison.png   — do the two groups separate on H?
  hurst_dfa_diagnostic.png — are the DFA fits clean (R² > 0.90)?
  hurst_energy_control.png — does the difference survive loudness control?

Next step:
  If energy Hurst separates groups → run arc_analysis.py to add
  arc shape classification. Then merge the two result files to
  get the full structural picture per set.
""")


if __name__ == "__main__":
    main()
